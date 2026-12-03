"""Point-trained heads, seed-averaged (3 seeds): each method against Sept 2 alone, with the copy test and border measures.
Per case the scores are averaged over seeds, then differences get a 95% range from resampling tiles (5,000). 2026-11-18.
Usage: python second_date\\supplement\\points_boundary_report.py [split]   reads results\\boundary_scoring_points\\,
       writes points_boundary_summary_<split>.csv and points_boundary_report_<split>.txt there
"""
import os, sys
import numpy as np, pandas as pd
split = sys.argv[1] if len(sys.argv) > 1 else "test"
D = os.path.join(os.environ.get("TREECROWN_ROOT", r"D:\QuebecTrees"), "results", "boundary_scoring_points")
rng = np.random.default_rng(0)
S = (0, 1, 2)
PRE = sys.argv[2] if len(sys.argv) > 2 else "P"                    # "PF" = heads fused on the 0.2 m grid (reference stays P_sept02)
TWO = ["avg", "concat", "diff", "taf", "taf_aux", "taf_ms", "attn"] if PRE == "P" else ["avg", "concat", "diff", "taf", "taf_aux", "attn"]
TAG = "" if PRE == "P" else "_" + PRE
GROUPS = {"sept02": [(f"P_sept02_s{s}", "amp") for s in S], "sept28": [(f"P_sept28_s{s}", "amp") for s in S],
          "late": [(f"P_late_s{s}", "normal") for s in S]}
for m in TWO:
    for v in ("normal", "dup", "other"):
        GROUPS[m if v == "normal" else f"{m}/{v}"] = [(f"{PRE}_{m}_s{s}", v) for s in S]

def avg(configs, kind, keys, metrics):
    dfs = [pd.read_csv(os.path.join(D, f"{split}__{m}__{v}__{kind}.csv")) for m, v in configs]
    base = dfs[0][keys + ([c for c in ("diff_species",) if c in dfs[0]])].copy()
    for mt in metrics:
        base[mt] = np.mean([base[keys].merge(d[keys + [mt]], on=keys, validate="one_to_one")[mt].values for d in dfs], 0)
    return base

def boot(df, v, n=5000):
    g = df.groupby("tile").indices; s = np.array([v[i].sum() for i in g.values()]); c = np.array([len(i) for i in g.values()])
    idx = rng.integers(0, len(s), (n, len(s))); m = s[idx].sum(1) / c[idx].sum(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

out = []
for kind, keys, metrics in (("crowns", ["tile", "cid", "prompt"], ["iou", "bf2"]), ("pairs", ["tile", "cid", "nb", "prompt"], ["f2", "spill"])):
    T = {g: avg(c, kind, keys, metrics) for g, c in GROUPS.items()}
    for prompt in ("centre", "jitter"):
        subsets = {"all": None} if kind == "crowns" else {"diff_species": True, "same_species": False}
        for sname, flag in subsets.items():
            def sel(g):
                d = T[g]; d = d[d.prompt == prompt]
                return d if flag is None else d[d.diff_species == flag]
            for mt in metrics:
                ref = sel("sept02")
                for g in GROUPS:
                    d = sel(g); assert (d[keys].values == ref[keys].values).all()
                    row = dict(prompt=prompt, measure=f"{mt}_{sname}", group=g, n=len(d), mean=d[mt].mean())
                    for name, r in (("vs_sept02", ref), ("vs_attn", sel("attn")), ("vs_own_normal", sel(g.split("/")[0]))):
                        if r is d or (name == "vs_own_normal" and "/" not in g) or (name == "vs_attn" and g in ("sept02", "attn")): continue
                        m, lo, hi = boot(d, d[mt].values - r[mt].values)
                        row[name] = m; row[name + "_lo"] = lo; row[name + "_hi"] = hi
                    out.append(row)
res = pd.DataFrame(out); res.to_csv(os.path.join(D, f"points_boundary_summary{TAG}_{split}.csv"), index=False)
f = lambda r, k: "" if pd.isna(r.get(k)) else f"{r[k]:+.4f} [{r[k + '_lo']:+.4f},{r[k + '_hi']:+.4f}]"
lines = []
for (prompt, measure), g in res.groupby(["prompt", "measure"], sort=False):
    lines.append(f"\n=== {split} / {prompt} point / {measure} (n = {g.n.iloc[0]}) ===")
    lines.append(f"{'group':15s} {'mean':>8s}  {'vs Sept 2 alone':28s} {'vs attention':28s} {'vs same method, real Sept 28':28s}")
    for _, r in g.iterrows():
        lines.append(f"{r.group:15s} {r['mean']:8.4f}  {f(r, 'vs_sept02'):28s} {f(r, 'vs_attn'):28s} {f(r, 'vs_own_normal'):28s}")
open(os.path.join(D, f"points_boundary_report{TAG}_{split}.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
