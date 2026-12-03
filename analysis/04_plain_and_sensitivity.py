"""Table VI (plain vs fine-tuned pipeline at 1.6 m) and Table VII (own-outline threshold 40/50/60%)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import OUT, RUNS
from pair_evaluation_rules import pair_table

d = pd.read_csv(os.path.join(OUT, "pair_outcomes.csv"), keep_default_na=False)
print("== Table VI: plain pipeline (rows) -> fine-tuned pipeline at 1.6 m (pooled over 3 runs) ==")
T = sum(pd.crosstab(d.plain, d[f"c{s}"]) for s in range(3))
print(pd.concat([T.sum(1).rename("n"), (100 * T.div(T.sum(1), axis=0)).round(1)], axis=1))
for sm in [0, 1]:
    x = d[(d.plain == "merged") & (d.same == sm)]
    print("plain-merged, same species" if sm else "plain-merged, mixed species", "-> separated:", round(100 * np.mean([(x[f"c{s}"] == "separated").mean() for s in range(3)]), 1), "%")
both = sum(((d[f"c{s}"] == "merged") & (d[f"f{s}"] == "merged")).sum() for s in range(3))
same = sum(((d[f"c{s}"] == "merged") & (d[f"f{s}"] == "merged") & (d.same == 1)).sum() for s in range(3))
print(f"merged at both spacings: {both} of {3 * len(d)} observations ({100 * both / (3 * len(d)):.1f}%), same species {100 * same / both:.0f}%")

print("\n== Table VII: own-outline threshold ==")
rows = []
for thr in [0.4, 0.5, 0.6]:
    for s in range(3):
        c = pair_table(RUNS[f"c{s}"], thr); f = pair_table(RUNS[f"f{s}"], thr)
        m = c.merge(f[["tile", "a", "b", "outcome"]], on=["tile", "a", "b"], suffixes=("_c", "_f"))
        rows.append(dict(thr=thr, sep16=(m.outcome_c == "separated").mean(), sep08=(m.outcome_f == "separated").mean(),
                         mer16=(m.outcome_c == "merged").mean(), mer08=(m.outcome_f == "merged").mean(),
                         miss_fix=((m.outcome_c == "missed") & (m.outcome_f == "separated")).sum(), miss_n=(m.outcome_c == "missed").sum(),
                         mer_fix=((m.outcome_c == "merged") & (m.outcome_f == "separated")).sum(), mer_n=(m.outcome_c == "merged").sum()))
R = pd.DataFrame(rows).groupby("thr").agg(sep16=("sep16", "mean"), sep08=("sep08", "mean"), mer16=("mer16", "mean"), mer08=("mer08", "mean"),
                                         miss_fix=("miss_fix", "sum"), miss_n=("miss_n", "sum"), mer_fix=("mer_fix", "sum"), mer_n=("mer_n", "sum"))
R[["sep16", "sep08", "mer16", "mer08"]] *= 100
R["missed_fixed"] = 100 * R.miss_fix / R.miss_n; R["merged_fixed"] = 100 * R.mer_fix / R.mer_n
print(R[["sep16", "sep08", "mer16", "mer08", "missed_fixed", "merged_fixed"]].round(1).to_string())
R.to_csv(os.path.join(OUT, "table_sensitivity.csv"))
