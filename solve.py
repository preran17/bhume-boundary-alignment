from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from scipy import ndimage
from shapely.affinity import translate
from shapely.ops import transform as shp_transform

from bhume import load, score, write_predictions
from bhume.geo import geom_to_imagery_crs, open_imagery, patch_for_plot


def to_lonlat(geom, src_crs: str):
    """Transform a geometry from src_crs back to EPSG:4326."""
    tf = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
    return shp_transform(lambda xs, ys, z=None: tf.transform(xs, ys), geom)


def normalize01(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    lo = np.percentile(arr, 5)
    hi = np.percentile(arr, 95)
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    arr = (arr - lo) / (hi - lo)
    return np.clip(arr, 0.0, 1.0)


def image_edge_map(rgb: np.ndarray) -> np.ndarray:
    gray = rgb.astype(np.float32).mean(axis=2) / 255.0
    gx = ndimage.sobel(gray, axis=1, mode="nearest")
    gy = ndimage.sobel(gray, axis=0, mode="nearest")
    edges = np.hypot(gx, gy)
    edges = ndimage.gaussian_filter(edges, sigma=1.0)
    return normalize01(edges)


def read_hint_patch(src, bounds, target_shape):
    """Read boundaries.tif over the same bounds as the imagery patch and resize if needed."""
    window = from_bounds(*bounds, transform=src.transform)
    arr = src.read(1, window=window, boundless=True, fill_value=0)
    arr = arr.astype(np.float32)

    if arr.shape != target_shape:
        zoom_y = target_shape[0] / max(arr.shape[0], 1)
        zoom_x = target_shape[1] / max(arr.shape[1], 1)
        arr = ndimage.zoom(arr, (zoom_y, zoom_x), order=1)

    return normalize01(arr)


def boundary_mask(geom_img, transform, shape):
    """Rasterize a polygon fill mask, then turn it into a thin boundary band."""
    fill = rasterize(
        [(geom_img, 1)],
        out_shape=shape,
        transform=transform,
        fill=0,
        all_touched=True,
        dtype=np.uint8,
    )

    if fill.max() == 0:
        return np.zeros(shape, dtype=bool)

    dil = ndimage.binary_dilation(fill, iterations=1)
    ero = ndimage.binary_erosion(fill, iterations=1)
    return np.logical_xor(dil, ero)


def score_candidate(geom_img, transform, edge_map, hint_map):
    mask = boundary_mask(geom_img, transform, edge_map.shape)
    n = int(mask.sum())
    if n < 20:
        return -1e9

    edge_score = float(edge_map[mask].mean())
    hint_score = float(hint_map[mask].mean()) if hint_map is not None else 0.0

    # Weighted blend: imagery edges are primary, boundary hints are a rough nudge.
    return 0.7 * edge_score + 0.3 * hint_score


def search_best_shift(official_img, transform, edge_map, hint_map):
    """Two-stage local search around the official geometry."""
    def grid(center_x, center_y, span, step):
        vals = []
        for dx in range(int(center_x - span), int(center_x + span) + 1, step):
            for dy in range(int(center_y - span), int(center_y + span) + 1, step):
                cand = translate(official_img, xoff=dx, yoff=dy)
                s = score_candidate(cand, transform, edge_map, hint_map)
                vals.append((s, dx, dy, cand))
        vals.sort(key=lambda t: t[0], reverse=True)
        return vals

    coarse = grid(0, 0, span=18, step=6)
    best0 = coarse[0]

    fine = grid(best0[1], best0[2], span=6, step=2)
    fine.sort(key=lambda t: t[0], reverse=True)

    return fine


def solve_village(village_dir: str):
    village = load(village_dir)

    rows = []

    with open_imagery(village.imagery_path) as img_src:
        hint_src = None
        if village.boundaries_path is not None:
            hint_src = open_imagery(village.boundaries_path)

        try:
            for pn, official_geom in village.plots.geometry.items():
                # Crop around the official plot.
                patch = patch_for_plot(img_src, official_geom, pad_m=40)

                # Build analysis maps in patch space.
                edge_map = image_edge_map(patch.image)

                hint_map = None
                if hint_src is not None:
                    hint_map = read_hint_patch(hint_src, patch.bounds, edge_map.shape)

                # Convert the official geometry into imagery CRS, then search local shifts.
                official_img = geom_to_imagery_crs(img_src, official_geom)
                candidates = search_best_shift(
                    official_img=official_img,
                    transform=patch.transform,
                    edge_map=edge_map,
                    hint_map=hint_map,
                )

                best_score, best_dx, best_dy, best_geom = candidates[0]
                second_score = candidates[1][0] if len(candidates) > 1 else best_score
                base_score = score_candidate(official_img, patch.transform, edge_map, hint_map)

                gap = max(0.0, best_score - second_score)
                gain = best_score - base_score

                # Confidence should mean "this is clearly better than the next choice".
                confidence = float(np.clip(0.5 + 4.0 * gap + 2.0 * max(gain, 0.0), 0.0, 1.0))

                # Conservative threshold: if the improvement is weak or ambiguous, flag it.
                if confidence < 0.60 or gain < 0.01 or gap < 0.01:
                    rows.append(
                        {
                            "plot_number": str(pn),
                            "status": "flagged",
                            "method_note": (
                                f"ambiguous: base={base_score:.3f}, best={best_score:.3f}, "
                                f"gap={gap:.3f}"
                            ),
                            "geometry": official_geom,
                        }
                    )
                else:
                    rows.append(
                        {
                            "plot_number": str(pn),
                            "status": "corrected",
                            "confidence": confidence,
                            "method_note": (
                                f"shift dx={best_dx}m dy={best_dy}m; "
                                f"base={base_score:.3f}, best={best_score:.3f}, gap={gap:.3f}"
                            ),
                            "geometry": to_lonlat(best_geom, img_src.crs),
                        }
                    )
        finally:
            if hint_src is not None:
                hint_src.close()

    preds = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    return preds


def main(village_dir: str) -> None:
    village = load(village_dir)
    preds = solve_village(village_dir)

    out_path = Path(village.dir) / "predictions.geojson"
    write_predictions(out_path, preds)

    print(f"Loaded {village.slug}")
    print(f"Wrote {len(preds)} predictions -> {out_path}")
    print()
    print(score(preds, village))


if __name__ == "__main__":
    village_dir = sys.argv[1] if len(sys.argv) > 1 else "data/vadnerbhairav"
    main(village_dir)