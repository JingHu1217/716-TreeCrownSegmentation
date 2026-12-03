"""Section IV-C and Fig. 2: for every pair merged at 1.6 m (run 0), IoU and coverage of the shared
predicted crown P with each of the two trees. Writes results_paper/merged_iou.csv."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import OUT, RUNS
from pair_evaluation_rules import reference, outlines

d = pd.read_csv(os.path.join(OUT, "pair_outcomes.csv"), keep_default_na=False)
rows = []
for tile, g in d[d.c0 == "merged"].groupby("tile"):
    cid, L = reference(tile), outlines(RUNS["c0"], tile)
    for r in g.itertuples():
        ma, mb = cid == r.a, cid == r.b
        ids, c = np.unique(L[ma], return_counts=True); P = L == ids[np.argmax(np.where(ids > 0, c, 0))]
        A, B, Pn, ia, ib = ma.sum(), mb.sum(), P.sum(), (P & ma).sum(), (P & mb).sum()
        rows.append(dict(tile=tile, a=r.a, b=r.b, same=r.same, A=A / 100, B=B / 100, P=Pn / 100, ovA=ia / 100, ovB=ib / 100,
                         covA=ia / A, covB=ib / B, iouA=ia / (A + Pn - ia), iouB=ib / (B + Pn - ib)))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "merged_iou.csv"), index=False)
both = ((R.iouA < 0.5) & (R.iouB < 0.5)).sum()
print(f"merged pairs: {len(R)}; IoU < 0.5 for both trees: {both} ({100 * both / len(R):.0f}%); for one tree: {len(R) - both}")
print(R[(R.tile == "r02_c00") & (R.a == 1317)].round(2).to_string())
