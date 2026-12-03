"""Summarise boundary_scoring.py output: means per subset and paired differences against the Sept 2 head,
with 95% ranges from resampling whole tiles (5,000 resamples). 2026-11-18.

Usage:  python second_date\\supplement\\boundary_report.py [ROOT] [--split test]
Output: ROOT\\results\\boundary_scoring\\summary_<split>.csv  (every metric, method, prompt and subset that was computed)
Reference for each method = the Sept 2 head with the same prompt and the same precision path
(sept02/amp for the fusion heads, sept02/normal for late fusion, Sept 28 alone and plain SAM).
Swap rows (dup / other) are compared with the same fusion head given the real Sept 28 ("normal").
"""
import os, sys, argparse
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("root", nargs="?", default=os.environ.get("TREECROWN_ROOT", r"D:\QuebecTrees")); ap.add_argument("--split", default="test")
a = ap.parse_args()
D = os.path.join(a.root, "results", "boundary_scoring")
FUS = ("attn", "taf_aux", "taf_ms")
rng = np.random.default_rng(0)

def load(mo, va, kind):
    p = os.path.join(D, f"{a.split}__{mo}__{va}__{kind}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None

def boot(df, col_a, col_b=None, n=5000):
    """Mean of col_a (or of col_a - col_b) over cases, with a tile-bootstrap 95% range."""
    v = df[col_a].values - (df[col_b].values if col_b else 0)
    g = df.groupby("tile").indices; s = np.array([v[i].sum() for i in g.values()]); c = np.array([len(i) for i in g.values()])
    idx = rng.integers(0, len(s), (n, len(s)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

PAIR_M = ("f1", "f2", "f4", "spill"); CROWN_M = ("iou", "bf1", "bf2", "bf4")
SUBSETS = {"all pairs": lambda d: d, "different species": lambda d: d[d.diff_species], "same species": lambda d: d[~d.diff_species],
           "conifer-deciduous": lambda d: d[d.groups == "conifer-deciduous"], "deciduous-deciduous, different species": lambda d: d[(d.groups == "deciduous-deciduous") & d.diff_species],
           "conifer-conifer, different species": lambda d: d[(d.groups == "conifer-conifer") & d.diff_species]}
configs = [("plain_sept02", "normal", ("sept02", "normal")), ("sept02", "normal", None), ("sept02", "amp", None),
           ("sept28", "normal", ("sept02", "normal")), ("late", "normal", ("sept02", "normal"))]
configs += [(m, "normal", ("sept02", "amp")) for m in FUS] + [(m, v, (m, "normal")) for m in FUS for v in ("dup", "other")]
out = []
for mo, va, ref in configs:
    for kind, metrics, keys in (("pairs", PAIR_M, ["tile", "cid", "nb", "prompt"]), ("crowns", CROWN_M, ["tile", "cid", "prompt"])):
        d = load(mo, va, kind)
        if d is None: continue
        r = load(*ref, kind) if ref else None
        if r is not None:
            d = d.merge(r[keys + list(metrics)], on=keys, suffixes=("", "_ref"), validate="one_to_one")
        for prompt, dp in d.groupby("prompt"):
            subsets = SUBSETS if kind == "pairs" else {"all crowns": lambda x: x}
            for sname, f in subsets.items():
                ds = f(dp)
                if len(ds) == 0: continue
                for mt in metrics:
                    row = dict(model=mo, variant=va, prompt=prompt, subset=sname, metric=mt, cases=len(ds), mean=ds[mt].mean())
                    if r is not None:
                        dm, lo, hi = boot(ds, mt, mt + "_ref")
                        row.update(reference="/".join(ref), diff=dm, lo=lo, hi=hi)
                    out.append(row)
res = pd.DataFrame(out); res.to_csv(os.path.join(D, f"summary_{a.split}.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)

def show(title, q):
    t = res.query(q).copy()
    t["change [95% range]"] = [f"{d:+.4f} [{l:+.4f}, {h:+.4f}]" if pd.notna(d) else "" for d, l, h in zip(t.get("diff", np.nan), t.get("lo", np.nan), t.get("hi", np.nan))]
    print(f"\n== {title} ==\n" + t[["model", "variant", "prompt", "subset", "metric", "cases", "mean", "change [95% range]"]].round(4).to_string(index=False))

for pr in ("jitter", "point1", "point3"):
    show(f"{a.split}, {pr}: whole-crown scores", f"prompt == '{pr}' and subset == 'all crowns' and metric in ('iou', 'bf2')")
    show(f"{a.split}, {pr}: shared edge score at 10 cm and spill, by species pairing",
         f"prompt == '{pr}' and subset in ('different species', 'same species') and metric in ('f2', 'spill')")
show(f"{a.split}, jitter: shared edge score at 5 and 20 cm", "prompt == 'jitter' and subset in ('different species', 'same species') and metric in ('f1', 'f4') and variant in ('normal', 'amp')")
show(f"{a.split}, jitter: shared edge score at 10 cm by leaf type", "prompt == 'jitter' and metric == 'f2' and variant in ('normal', 'amp') and subset.str.contains('-')")
