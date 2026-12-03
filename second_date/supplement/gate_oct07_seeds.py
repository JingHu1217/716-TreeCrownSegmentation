"""Oct 7 gate follow-up: point Temporal Affinity, seeds 0-2, validation. Per seed: Oct 7 head and Sept 28 head, each minus
Sept 2 alone of the same seed; mean and std over seeds; paired difference Oct 7 - Sept 28 with a tile bootstrap of the
3-seed mean. 2026-12-01.  Usage: python second_date\\supplement\\gate_oct07_seeds.py  -> results\\gate_oct07_seeds_val.txt
"""
import os, numpy as np, pandas as pd
R = os.path.join(os.environ.get("TREECROWN_ROOT", r"D:\QuebecTrees"), "results"); P = os.path.join(R, "boundary_scoring_points"); rng = np.random.default_rng(0)

def load(run, var, prompt):
    c = pd.read_csv(os.path.join(P, f"val__{run}__{var}__crowns.csv")).set_index(["zone", "tile", "cid", "prompt"]).sort_index().xs(prompt, level="prompt")
    p = pd.read_csv(os.path.join(P, f"val__{run}__{var}__pairs.csv")).set_index(["zone", "tile", "cid", "nb", "prompt"]).sort_index().xs(prompt, level="prompt")
    return {"overlap": c.iou, "edge": c.bf2, "shared edge, diff species": p.f2[p.diff_species], "shared edge, same species": p.f2[~p.diff_species],
            "spill, diff species": p.spill[p.diff_species], "spill, same species": p.spill[~p.diff_species]}

def boot(d):   # d: per-item difference (mean over seeds); resample tiles
    tiles = d.index.get_level_values("tile") + "_" + d.index.get_level_values("zone").astype(str)
    ut, inv = np.unique(tiles, return_inverse=True); s = np.bincount(inv, d.values, len(ut)); n = np.bincount(inv, minlength=len(ut))
    bt = rng.integers(0, len(ut), (5000, len(ut))); m = s[bt].sum(1) / n[bt].sum(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

lines = []
for prompt in ("jitter", "centre"):
    S = [(load(f"P_sept02_s{s}", "amp", prompt), load(f"P_taf_s{s}", "normal", prompt), load(f"P07_taf_s{s}", "normal", prompt),
          load(f"P07_taf_s{s}", "dup", prompt), load(f"P07_taf_s{s}", "other", prompt)) for s in (0, 1, 2)]
    lines.append(f"\n=== Point Temporal Affinity, prompt {prompt} (validation, seeds 0-2; mean ± std over seeds) ===")
    lines.append(f"{'measure':27s} {'Sept 28 vs Sept 2':>18s} {'Oct 7 vs Sept 2':>18s} {'Oct 7 - Sept 28 [95%]':>28s} {'Oct 7 copy vs Sept 2':>21s} {'Oct 7 other tile vs Sept 2':>27s}")
    for k in S[0][0]:
        g = lambda i: np.array([x[i][k].mean() - x[0][k].mean() for x in S])
        g28, g07, gdup, goth = g(1), g(2), g(3), g(4)
        lo, hi = boot(sum(x[2][k] - x[1][k] for x in S) / 3)
        f = lambda a: f"{a.mean():+.4f} ± {a.std(ddof=1):.4f}"
        lines.append(f"{k:27s} {f(g28):>18s} {f(g07):>18s} {f(g07 - g28):>16s} [{lo:+.4f},{hi:+.4f}] {f(gdup):>21s} {f(goth):>27s}")
lines.append("\nSpill in percentage points (lower is better). jitter = random inner point, centre = centre point. 95% range: 5,000 tile resamples of the 3-seed mean difference.")
open(os.path.join(R, "gate_oct07_seeds_val.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n"); print("\n".join(lines))
