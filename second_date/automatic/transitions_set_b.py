"""What happens to each touching pair when the second date is added (Sept 2 alone -> Temporal Affinity, same seed,
same click spacing; pooled over seeds 0-2). Set B counterpart of analysis/03_transitions.py, same contrasts and the same
tile bootstrap (2,000 resamples, seed 0).

Reads results_paper/set_b/pairs_test.csv.gz (written by rescore_pairs.py), so it runs without the data folder.
Usage: python second_date/automatic/transitions_set_b.py   -> results_paper/set_b/transitions_set_b.txt
"""
import os
import numpy as np, pandas as pd

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results_paper", "set_b")
P = pd.read_csv(os.path.join(D, "pairs_test.csv.gz"))
P = P[(P.variant == "normal") & P.run.isin(["P_sept02", "P_taf"])]
K = ["zone", "tile", "crown_a", "crown_b", "seed", "grid"]
W = P.pivot_table(index=K + ["same_species", "smaller_area_m2"], columns="run", values="outcome", aggfunc="first").reset_index()
W["state"] = W.P_sept02.str.replace("_", "-")                  # separated / merged / missed-insufficient / missed-fragmented
W["c"] = W.P_sept02.str.replace(r"missed_.*", "missed", regex=True); W["f"] = W.P_taf.str.replace(r"missed_.*", "missed", regex=True)
W["sep"] = (W.f == "separated").astype(float)
pct = lambda x: round(100 * x, 1)
L = ["Sept 2 alone -> Sept 2 + Sept 28 (Temporal Affinity), test, pooled over seeds 0-2 (n = pair observations)."]

def contrasts(x):
    g = lambda m: 100 * x.sep[m].mean()
    unc = x.state == "missed-insufficient"; frg = x.state == "missed-fragmented"; mis = x.c == "missed"; mrg = x.c == "merged"
    return dict(fragmented_separated=g(frg), undercovered_separated=g(unc), fragmented_minus_undercovered=g(frg) - g(unc),
                missed_separated=g(mis), merged_separated=g(mrg), missed_minus_merged=g(mis) - g(mrg),
                missed_diff_minus_same=g(mis & (x.same_species == 0)) - g(mis & (x.same_species == 1)))

for grid in (1.6, 0.8):
    x = W[np.isclose(W.grid, grid)]
    L.append(f"\n=== clicks every {grid} m ===")
    T = pd.crosstab(x.state, x.f)
    L.append("Outcome with the second date (%) by outcome with Sept 2 alone:\n" +
             pd.concat([T.sum(axis=1).rename("n"), (100 * T.div(T.sum(axis=1), axis=0)).round(1)], axis=1).to_string())
    est = contrasts(x); rng = np.random.default_rng(0); G = {t: g for t, g in x.groupby("tile")}; keys = list(G)
    B = pd.DataFrame([contrasts(pd.concat([G[k] for k in rng.choice(keys, len(keys))])) for _ in range(2000)])
    L.append("Separated with the second date, % of pairs in each group, [95% range over tiles, 2,000 resamples]:")
    for k, v in est.items():
        L.append(f"  {k:32s} {v:6.1f}  [{np.percentile(B[k], 2.5):.1f}, {np.percentile(B[k], 97.5):.1f}]")
    x = x.assign(bin=pd.cut(x.smaller_area_m2, [0, 2, 4, 6, 10, 1e9], labels=["<2", "2-4", "4-6", "6-10", ">10"]))
    L.append("Missed with Sept 2 alone -> separated, by area of the smaller crown (m2): " +
             str(x[x.c == "missed"].groupby("bin", observed=False).sep.mean().mul(100).round(1).to_dict()))
fo = os.path.join(D, "transitions_set_b.txt"); open(fo, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
