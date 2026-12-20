"""Clip public-domain Natural Earth land polygons to a Pacific-centered map."""

from pathlib import Path

import shapefile
from shapely.affinity import translate
from shapely.geometry import box, shape
from shapely.ops import unary_union

from buoyscope.data import RAW, ensure

LINK = "https://naturalearth.s3.amazonaws.com/50m_physical/ne_50m_land.zip"
SHA = "0b8e670cf80dce9cbebe2a193bc44ba5602758c22e1fa603980553646d7ff162"


def coast():
    filename = RAW / "ne_50m_land.zip"
    ensure(LINK, filename, SHA)
    window = box(110, -40, 290, 40)
    rows = []
    with shapefile.Reader(str(filename)) as reader:
        for feature in reader.iterShapes():
            x, y, u, v = feature.bbox
            if y > 40 or v < -40 or (x > -70 and u < 110):
                continue
            poly = shape(feature.__geo_interface__)
            for offset in (0, 360):
                clipped = translate(poly, xoff=offset).intersection(window)
                if not clipped.is_empty:
                    rows.append(clipped)
    combined = unary_union(rows).simplify(0.042, preserve_topology=True)
    paths = []
    for p in combined.geoms:
        if p.area < 0.003:
            continue
        for ring in [p.exterior, *p.interiors]:
            coords = "L".join(
                f"{(x - 115) * 10:.1f} {(35 - y) * 10:.1f}" for x, y in ring.coords[:-1]
            )
            paths.append("M" + coords + "Z")
    Path("docs/land.txt").write_text("".join(paths) + "\n")
    print(len(paths), "coastline paths")


if __name__ == "__main__":
    coast()
