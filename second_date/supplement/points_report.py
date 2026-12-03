"""Point-prompt runs (P_<method>_s<seed>): per-seed test scores and seed-averaged paired differences against
Sept 2 alone, with a tile bootstrap. 2026-11-18.
Usage: python second_date\\supplement\\points_report.py [ROOT]   -> results\\points_summary.csv, results\\points_report.txt
"""
import os, sys, numpy as np, pandas as pd
root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("TREECROWN_ROOT", r"D:\QuebecTrees")
R = os.path.join(root, "results")
METHODS = ["sept02", "sept28", "avg", "concat", "diff", "taf", "taf_aux", "taf_ms", "attn"]
SEEDS = [0, 1, 2]
out, lines = [], []
for split in ("val", "test"):
    d = {}
    for m in METHODS:
        for s in SEEDS:
            x = pd.read_csv(os.path.join(R, f"P_{m}_s{s}", f"{split}_per_crown.csv"))
            d[(m, s)] = x.set_index(["tile", "cid", "prompt"])[["iou", "bf"]].sort_index()
    idx = d[("sept02", 0)].index
    assert all(v.index.equals(idx) for v in d.values())
    avg = {m: sum(d[(m, s)] for s in SEEDS) / len(SEEDS) for m in METHODS}      # seed-averaged per crown
    rng = np.random.default_rng(0)
    for prompt in ("centre", "jitter"):
        lines.append(f"\n=== {split} / {prompt} point ({(idx.get_level_values('prompt') == prompt).sum()} crowns) ===")
        lines.append(f"{'method':9s} {'IoU per seed':24s} {'edge per seed':24s}  IoU diff [95%]              edge diff [95%]")
        base = avg["sept02"].xs(prompt, level="prompt")
        tiles = base.index.get_level_values("tile").values; ut, inv = np.unique(tiles, return_inverse=True)
        boot = rng.integers(0, len(ut), (5000, len(ut)))
        for m in METHODS:
            per = [d[(m, s)].xs(prompt, level="prompt").mean() for s in SEEDS]
            row = dict(split=split, prompt=prompt, method=m, iou=np.mean([p.iou for p in per]), edge=np.mean([p.bf for p in per]),
                       iou_min=min(p.iou for p in per), iou_max=max(p.iou for p in per),
                       edge_min=min(p.bf for p in per), edge_max=max(p.bf for p in per))
            txt = ""
            if m != "sept02":
                df = avg[m].xs(prompt, level="prompt") - base
                for c, name in (("iou", "iou"), ("bf", "edge")):
                    v = df[c].values; ts = np.bincount(inv, v, len(ut)); tn = np.bincount(inv, minlength=len(ut))
                    b = ts[boot].sum(1) / tn[boot].sum(1); lo, hi = np.percentile(b, [2.5, 97.5])
                    row.update({f"d_{name}": v.mean(), f"d_{name}_lo": lo, f"d_{name}_hi": hi})
                    txt += f"  {v.mean():+.4f} [{lo:+.4f},{hi:+.4f}]"
                # per-seed differences (same seed pairing) to see consistency
                ps = [(d[(m, s)].xs(prompt, level="prompt") - d[("sept02", s)].xs(prompt, level="prompt")).mean() for s in SEEDS]
                txt += "   per seed IoU " + " ".join(f"{p.iou:+.4f}" for p in ps) + " edge " + " ".join(f"{p.bf:+.4f}" for p in ps)
            out.append(row)
            lines.append(f"{m:9s} {' '.join(f'{p.iou:.4f}' for p in per):24s} {' '.join(f'{p.bf:.4f}' for p in per):24s}{txt}")
pd.DataFrame(out).to_csv(os.path.join(R, "points_summary.csv"), index=False)
open(os.path.join(R, "points_report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
