# Step 0: build crowns.csv and touching_pairs.csv from the Quebec Trees crown polygons.
# (Code for "Temporal Affinity: Adding a Temporal Dimension to the Segment Anything Model for Tree Crown Delineation"; see README.md)
"""Builds the two reference tables in data_tables/ from the dataset's crown polygons.

Input : <TREECROWN_ROOT>/extracted/labels/shapefile/Z{1,2,3}_polygons.shp   (Quebec Trees dataset)
Output: <TREECROWN_ROOT>/tiles/crowns.csv and touching_pairs.csv  (compare with data_tables/)

crowns.csv         one row per polygon: zone, cid (= shapefile FID + 1, the same id that step 1 burns into
                   the crown-ID rasters), raw and merged label, whether the species is known, group,
                   area (m2), bounding box, number of touching neighbours
touching_pairs.csv one row per pair of polygons in the same zone whose outlines, each grown by 0.15 m,
                   intersect (shared boundary, overlap, or a gap of up to about 0.3 m from digitizing):
                   zone, cid_a < cid_b, labels, pair_type = same | mixed | unknown
                   (unknown: at least one crown is labelled only to genus or group, e.g. "Acer", "Feuillus")
Labels: the three spruces (PIGL, PIMA, PIRU) are merged into "Picea" and the poplars (POBA, POGR, POTR)
into "Populus"; groups are conifer, broadleaf and dead ("Mort").
Usage: python pipeline/step0_make_reference_tables.py [ROOT]   (needs geopandas, shapely)
"""
import os, sys
import numpy as np, pandas as pd, geopandas as gpd

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("TREECROWN_ROOT", r"D:\QuebecTrees")
SHP = os.path.join(ROOT, "extracted", "labels", "shapefile", "Z{}_polygons.shp")
OUT = os.path.join(ROOT, "tiles"); os.makedirs(OUT, exist_ok=True)

BUFFER = 0.15                                                             # m, added around every polygon
MERGE = {"PIGL": "Picea", "PIMA": "Picea", "PIRU": "Picea", "POBA": "Populus", "POGR": "Populus", "POTR": "Populus"}
NOT_SPECIES = {"Acer", "Betula", "Conifere", "Feuillus"}                     # genus or group only
CONIFER = {"ABBA", "LALA", "Picea", "PIST", "THOC", "TSCA", "Conifere"}
group = lambda lab: "dead" if lab == "Mort" else ("conifer" if lab in CONIFER else "broadleaf")

def label_column(df):
    """The text column that holds the species codes (e.g. ABBA, ACRU)."""
    for c in df.columns:
        if c != "geometry" and df[c].astype(str).isin(["ACRU", "ABBA", "BEPA"]).any():
            return c
    sys.exit("no label column with species codes found in " + ", ".join(df.columns))

crowns, pairs = [], []
for z in (1, 2, 3):
    g = gpd.read_file(SHP.format(z)).reset_index(drop=True)
    col = label_column(g)
    g["cid"] = np.arange(1, len(g) + 1)                                       # FID + 1, as in step 1
    g["label_raw"] = g[col].astype(str).str.strip()
    g["label"] = g.label_raw.map(lambda s: MERGE.get(s, s))
    g["species_known"] = ~g.label.isin(NOT_SPECIES)
    g["group"] = g.label.map(group)
    # touching pairs: each polygon is grown by 0.15 m and two crowns touch if the grown polygons intersect,
    # i.e. they share a boundary, overlap, or are separated only by a small digitizing gap (about 0.3 m)
    grown = g.geometry.buffer(BUFFER)
    left, right = grown.sindex.query(grown, predicate="intersects")
    keep = left < right
    pz = pd.DataFrame(dict(a=left[keep], b=right[keep]))
    for r in pz.itertuples():
        A, B = g.iloc[r.a], g.iloc[r.b]
        kind = "unknown" if not (A.species_known and B.species_known) else ("same" if A.label == B.label else "mixed")
        pairs.append(dict(zone=z, cid_a=int(A.cid), cid_b=int(B.cid), label_a=A.label, label_b=B.label, pair_type=kind))
    n_touch = np.bincount(np.concatenate([pz.a.values, pz.b.values]), minlength=len(g))
    b = g.geometry.bounds
    for i, r in g.iterrows():
        crowns.append(dict(zone=z, cid=int(r.cid), label_raw=r.label_raw, label=r.label, species_known=bool(r.species_known),
                           group=r.group, area_m2=round(r.geometry.area, 3), xmin=round(b.minx[i], 3), ymin=round(b.miny[i], 3),
                           xmax=round(b.maxx[i], 3), ymax=round(b.maxy[i], 3), n_touching=int(n_touch[i])))
    print(f"zone {z}: {len(g)} crowns, {int(keep.sum())} touching pairs (label column '{col}')")

pd.DataFrame(crowns).to_csv(os.path.join(OUT, "crowns.csv"), index=False)
pd.DataFrame(pairs).sort_values(["zone", "cid_a", "cid_b"]).to_csv(os.path.join(OUT, "touching_pairs.csv"), index=False)
print("wrote", os.path.join(OUT, "crowns.csv"), "and touching_pairs.csv")

# check against the released tables, if they are next to this repository
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_tables", "touching_pairs.csv")
if os.path.exists(here):
    old = pd.read_csv(here); new = pd.DataFrame(pairs)
    k = lambda d: set(zip(d.zone, d.cid_a, d.cid_b, d.label_a, d.label_b, d.pair_type))
    print(f"released pairs {len(old)}, rebuilt {len(new)}, identical rows {len(k(old) & k(new))}")
