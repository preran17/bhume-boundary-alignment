from bhume import load

village = load("data/vadnerbhairav")

for pn in village.example_truths.index:
    official = village.plots.loc[pn, "geometry"]
    truth = village.example_truths.loc[pn, "geometry"]

    print(f"\nPlot {pn}")
    print("Official centroid:", official.centroid.x, official.centroid.y)
    print("Truth centroid:   ", truth.centroid.x, truth.centroid.y)

    dx = truth.centroid.x - official.centroid.x
    dy = truth.centroid.y - official.centroid.y

    print("Shift:", dx, dy)