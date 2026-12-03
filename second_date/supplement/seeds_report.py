"""Seed-averaged comparison: attention (3 seeds) vs Sept 2 alone (3 seeds, retrained), with the copy test.
Per case the scores are averaged over seeds, then differences get a 95% range from resampling tiles (5,000). 2026-11-18.
Usage: python second_date\\supplement\\seeds_report.py [split]      reads results\\boundary_scoring\\, prints a table and writes seeds_summary_<split>.csv
"""
import os, sys
import numpy as np, pandas as pd
split = sys.argv[1] if len(sys.argv) > 1 else "test"
D = os.path.join(os.environ.get("TREECROWN_ROOT", r"D:\QuebecTrees"), "results", "boundary_scoring")
rng = np.random.default_rng(0)
SEPT2 = [("B1_sept02_s0", "amp"), ("B1_sept02_s1", "amp"), ("B1_sept02_s2", "amp")]
ATTN = ["attn", "F5_attn_s1", "F5_attn_s2"]
GROUPS = {"Sept 2 alone": SEPT2, "attention": [(m, "normal") for m in ATTN], "attention, Sept 28 replaced by Sept 2 copy": [(m, "dup") for m in ATTN],
          "attention, Sept 28 from another tile": [(m, "other") for m in ATTN]}

def avg(configs, kind, keys, metrics):
    dfs = [pd.read_csv(os.path.join(D, f"{split}__{m}__{v}__{kind}.csv")) for m, v in configs]
    base = dfs[0][keys + ([c for c in ("diff_species",) if c in dfs[0]])].copy()
    for mt in metrics:
        cols = [base[keys].merge(d[keys + [mt]], on=keys, validate="one_to_one")[mt].values for d in dfs]
        base[mt] = np.mean(cols, 0)
    return base

def boot(df, v, n=5000):
    g = df.groupby("tile").indices; s = np.array([v[i].sum() for i in g.values()]); c = np.array([len(i) for i in g.values()])
    idx = rng.integers(0, len(s), (n, len(s))); m = s[idx].sum(1) / c[idx].sum(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

out = []
for kind, keys, metrics in (("crowns", ["tile", "cid", "prompt"], ["iou", "bf2"]), ("pairs", ["tile", "cid", "nb", "prompt"], ["f2", "spill"])):
    T = {g: avg(c, kind, keys, metrics) for g, c in GROUPS.items()}
    for prompt in ("jitter", "point1"):
        subsets = {"all crowns": None} if kind == "crowns" else {"different species": True, "same species": False}
        for sname, flag in subsets.items():
            for mt in metrics:
                def sel(g):
                    d = T[g]; d = d[d.prompt == prompt]
                    return d if flag is None else d[d.diff_species == flag]
                ref = sel("Sept 2 alone")
                for g in GROUPS:
                    d = sel(g); assert (d[keys].values == ref[keys].values).all()
                    row = dict(prompt=prompt, subset=sname, metric=mt, group=g, mean=d[mt].mean())
                    if g != "Sept 2 alone":
                        m, lo, hi = boot(d, d[mt].values - ref[mt].values); row["vs Sept 2 alone"] = f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                    if g.startswith("attention,"):
                        a_ = sel("attention"); m, lo, hi = boot(d, d[mt].values - a_[mt].values); row["vs attention"] = f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                    out.append(row)
res = pd.DataFrame(out).astype(object).fillna(""); res.to_csv(os.path.join(D, f"seeds_summary_{split}.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_colwidth", 60)
print(res.round(4).to_string(index=False))
