"""Checks of the pair rule reported in Sections 3.2 and 4.4 (set A, six test runs).

1. Ties: how many evaluated crowns have two predicted crowns that both qualify as own outline
   (exact 50/50 ties at the 50% threshold; two crowns >= 40% at the 40% threshold).
2. Touching pairs: share of the pairs in touching_pairs.csv whose crowns are also adjacent
   (8-neighbour) in the 5 cm crown-ID raster.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import RUNS
from pair_evaluation_rules import reference, outlines, TEST, PAIRS

print("== 1. own-outline ties ==")
for key in ["c0", "c1", "c2", "f0", "f1", "f2"]:
    run = RUNS[key]; two40 = n40 = tie50 = 0
    for tile in TEST:
        cid = reference(tile); lab = outlines(run, tile)
        border = set(np.unique(np.concatenate([cid[0], cid[-1], cid[:, 0], cid[:, -1]])))
        area = np.bincount(cid.ravel()); m = (cid > 0) & (lab > 0)
        k, n = np.unique(cid[m] * 100000 + lab[m], return_counts=True)
        d = pd.DataFrame(dict(c=k // 100000, n=n)); d["share"] = d.n / area[d.c]; d = d[~d.c.isin(border)]
        q = d[d.share >= 0.4].groupby("c").size(); two40 += (q >= 2).sum(); n40 += len(q)
        tie50 += (d[d.share == 0.5].groupby("c").size() >= 2).sum()
    print(f"{run}: 40% threshold, crowns with two qualifying predicted crowns {two40} of {n40}; exact 50/50 ties {tie50}")

print("\n== 2. touching pairs adjacent in the 5 cm raster ==")
tot = adj = 0
for tile in TEST:
    cid = reference(tile, step=1)
    border = set(np.unique(np.concatenate([cid[0], cid[-1], cid[:, 0], cid[:, -1]]))); ids = set(np.unique(cid)) - border - {0}
    pr = set()
    for a, b in [(cid[:, :-1], cid[:, 1:]), (cid[:-1, :], cid[1:, :]), (cid[:-1, :-1], cid[1:, 1:]), (cid[:-1, 1:], cid[1:, :-1])]:
        mm = (a > 0) & (b > 0) & (a != b); pr |= set(zip(np.minimum(a[mm], b[mm]), np.maximum(a[mm], b[mm])))
    for r in PAIRS[PAIRS.cid_a.isin(ids) & PAIRS.cid_b.isin(ids)].itertuples():
        tot += 1; adj += (min(r.cid_a, r.cid_b), max(r.cid_a, r.cid_b)) in pr
print(f"pairs: {tot}; adjacent in the raster: {adj} ({100 * adj / tot:.1f}%)")
