"""Table III: overall results (pair outcomes and crown-level P/R/F1) from the auto_cues summaries.
Crown-level scores: one-to-one matching with IoU > 0.5 against the 4,052 evaluated reference crowns
(computed inside tool/auto_cues.py, function score_tile)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import AUTO, SUMMARIES, OUT

def load(f):
    r = pd.read_csv(os.path.join(AUTO, f)).iloc[0]
    tp = r.recall * r.crowns
    return dict(separated=100 * r.separated, merged=100 * r.merged_pairs, missed=100 * (1 - r.separated - r.merged_pairs),
                precision=r.precision, recall=r.recall, F1=r.F1, mean_iou=r.mean_iou,
                predicted=r.outlines, correct_TP=tp, wrong_FP=r.outlines - tp, missed_FN=r.crowns - tp)

rows = [dict(setting="plain SAM 2.1, 1.6 m", **load(SUMMARIES["plain"]))]
for sp in ["1.6", "0.8"]:
    runs = pd.DataFrame([load(f) for f in SUMMARIES[sp]])
    rows.append(dict(setting=f"fine-tuned, {sp} m (mean)", **runs.mean().to_dict()))
    rows.append(dict(setting=f"fine-tuned, {sp} m (sd)", **runs.std().to_dict()))
T = pd.DataFrame(rows).set_index("setting").T
T.to_csv(os.path.join(OUT, "table_overall.csv")); print(T.round(3).to_string())
