"""Step 1: outcome of every touching test pair in every saved automatic-mode run.

Output: results_paper/pair_outcomes.csv  (one row per pair; 5,935 rows)
  <run>      : separated / merged / missed   for plain, c0..c2 (1.6 m), f0..f2 (0.8 m)
  <run>_why  : insufficient / fragmented     (only for missed pairs)
  same       : 1 if both crowns are the same species
  min_area   : area (m2) of the smaller crown of the pair; size = tercile of min_area (small/medium/large)
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import RUNS, OUT
from pair_evaluation_rules import pair_table, CROWNS

table = None
for key, run in RUNS.items():
    t = pair_table(run).rename(columns={"outcome": key, "missed_type": key + "_why"})
    table = t if table is None else table.merge(t.drop(columns="pair_type"), on=["tile", "a", "b"])
    print(f"{key:6s} {run:20s}", t[key].value_counts(normalize=True).round(3).to_dict())
table["same"] = (table.pair_type == "same").astype(int)
table["min_area"] = np.minimum(CROWNS.loc[table.a, "area_m2"].values, CROWNS.loc[table.b, "area_m2"].values)
table["size"] = pd.qcut(table.min_area, 3, labels=["small", "medium", "large"]).astype(str)
table.to_csv(os.path.join(OUT, "pair_outcomes.csv"), index=False)
print(len(table), "pairs ->", os.path.join(OUT, "pair_outcomes.csv"))
