"""0.2 m grid point runs (PF_<method>_s<seed>) against Sept 2 alone (P_sept02) and against the same method fused on the
0.8 m grid (P_<method>). Seed-averaged per crown, 95% range from 5,000 tile resamples. 2026-11-19.
Usage: python second_date\\supplement\\points_fine_report.py [ROOT]  -> results\\points_fine_report.txt, points_fine_summary.csv
"""
import os, sys, numpy as np, pandas as pd
root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("TREECROWN_ROOT", r"D:\QuebecTrees")
R = os.path.join(root, "results"); SEEDS = [0, 1, 2]
METHODS = ["avg", "concat", "diff", "taf", "taf_aux", "attn"]
def load(run, split):
    return pd.read_csv(os.path.join(R, run, f"{split}_per_crown.csv")).set_index(["tile", "cid", "prompt"])[["iou", "bf"]].sort_index()
out, lines = [], []
for split in ("val", "test"):
    A = lambda pre, m: sum(load(f"{pre}_{m}_s{s}", split) for s in SEEDS) / len(SEEDS)
    base = A("P", "sept02"); rng = np.random.default_rng(0)
    for prompt in ("centre", "jitter"):
        b = base.xs(prompt, level="prompt"); tiles = b.index.get_level_values("tile").values
        ut, inv = np.unique(tiles, return_inverse=True); boot = rng.integers(0, len(ut), (5000, len(ut)))
        def ci(v):
            ts = np.bincount(inv, v, len(ut)); tn = np.bincount(inv, minlength=len(ut)); bb = ts[boot].sum(1) / tn[boot].sum(1)
            return f"{v.mean():+.4f} [{np.percentile(bb, 2.5):+.4f},{np.percentile(bb, 97.5):+.4f}]", v.mean()
        lines.append(f"\n=== {split} / {prompt} point: Sept 2 alone IoU {b.iou.mean():.4f} edge {b.bf.mean():.4f} ===")
        lines.append(f"{'method':8s} {'grid':6s} {'IoU':>7s} {'edge':>7s}  {'IoU vs Sept 2 alone':27s} {'edge vs Sept 2 alone':27s} {'IoU 0.2 m vs 0.8 m':27s} {'edge 0.2 m vs 0.8 m':27s}")
        for m in METHODS:
            c = A("P", m).xs(prompt, level="prompt"); f = A("PF", m).xs(prompt, level="prompt")
            assert c.index.equals(b.index) and f.index.equals(b.index)
            for grid, d in (("0.8 m", c), ("0.2 m", f)):
                t = [ci((d[k] - b[k]).values) for k in ("iou", "bf")]
                u = [ci((f[k] - c[k]).values) for k in ("iou", "bf")] if grid == "0.2 m" else [("", np.nan)] * 2
                per = " ".join(f"{load(('P' if grid == '0.8 m' else 'PF') + f'_{m}_s{s}', split).xs(prompt, level='prompt').iou.mean():.4f}" for s in SEEDS)
                lines.append(f"{m:8s} {grid:6s} {d.iou.mean():7.4f} {d.bf.mean():7.4f}  {t[0][0]:27s} {t[1][0]:27s} {u[0][0]:27s} {u[1][0]:27s} seeds IoU {per}")
                out.append(dict(split=split, prompt=prompt, method=m, grid=grid, iou=d.iou.mean(), edge=d.bf.mean(), d_iou=t[0][1], d_edge=t[1][1], fine_vs_coarse_iou=u[0][1], fine_vs_coarse_edge=u[1][1]))
pd.DataFrame(out).to_csv(os.path.join(R, "points_fine_summary.csv"), index=False)
open(os.path.join(R, "points_fine_report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
