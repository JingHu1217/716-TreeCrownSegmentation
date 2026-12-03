"""Oct 7 gate (task step 1): on VALIDATION, seed 0, each method with Oct 7 as second date against the same method with Sept 28,
and both against Sept 2 alone. Yardstick: the spread over seeds 0-2 of the Sept 28 version's gain over Sept 2 alone (point
heads; box: attention seeds). Copy test: Oct 7 head with the second date replaced by a Sept 2 copy. 2026-12-01.
Usage: python second_date\\supplement\\gate_oct07_report.py   -> results\\gate_oct07_val.txt
"""
import os, re, numpy as np, pandas as pd
R = os.path.join(os.environ.get("TREECROWN_ROOT", r"D:\QuebecTrees"), "results"); rng = np.random.default_rng(0)
P, B = os.path.join(R, "boundary_scoring_points"), os.path.join(R, "boundary_scoring")

def load(d, run, var):
    c = pd.read_csv(os.path.join(d, f"val__{run}__{var}__crowns.csv")).set_index(["zone", "tile", "cid", "prompt"]).sort_index()
    p = pd.read_csv(os.path.join(d, f"val__{run}__{var}__pairs.csv")).set_index(["zone", "tile", "cid", "nb", "prompt"]).sort_index()
    return c, p

def measures(x, prompt):
    c, p = x; c = c.xs(prompt, level="prompt"); p = p.xs(prompt, level="prompt")
    return {"overlap": c.iou, "edge": c.bf2, "shared edge, diff species": p.f2[p.diff_species], "shared edge, same species": p.f2[~p.diff_species],
            "spill, diff species": p.spill[p.diff_species], "spill, same species": p.spill[~p.diff_species]}

def diff_ci(a, b):
    d = (a - b); tiles = d.index.get_level_values("tile") + "_" + d.index.get_level_values("zone").astype(str)
    ut, inv = np.unique(tiles, return_inverse=True); s = np.bincount(inv, d.values, len(ut)); n = np.bincount(inv, minlength=len(ut))
    bt = rng.integers(0, len(ut), (5000, len(ut))); m = s[bt].sum(1) / n[bt].sum(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

lines = []
def block(title, d, ref, pairs, prompt, spread_runs):
    lines.append(f"\n=== {title}, prompt {prompt} (validation, seed 0) ===")
    lines.append(f"{'method':32s} {'measure':27s} {'Sept 28 vs Sept 2':>18s} {'Oct 7 vs Sept 2':>18s} {'Oct 7 vs Sept 28 [95%]':>30s} {'Sept 28 seed spread':>20s} {'Oct 7 copy vs Sept 2':>21s}")
    base = measures(load(d, *ref), prompt)
    for name, r28, r07 in pairs:
        V = lambda r: "amp" if re.match(r"(P_(sept02|sept28|oct07)|B1_sept02)_s", r) else "normal"   # single-date heads are stored as "amp"
        m28, m07 = measures(load(d, r28, V(r28)), prompt), measures(load(d, r07, V(r07)), prompt)
        mdup = measures(load(d, r07, "dup"), prompt) if os.path.exists(os.path.join(d, f"val__{r07}__dup__crowns.csv")) else None
        spread = {}
        if spread_runs.get(name):
            for k in base:
                g = [measures(load(d, rr, "normal"), prompt)[k].mean() - measures(load(d, rs, "amp"), prompt)[k].mean() for rr, rs in spread_runs[name]]
                spread[k] = np.std(g, ddof=1)
        for k in base:
            a28, a07 = m28[k].mean() - base[k].mean(), m07[k].mean() - base[k].mean()
            m, lo, hi = diff_ci(m07[k], m28[k])
            dup = f"{mdup[k].mean() - base[k].mean():+.4f}" if mdup else ""
            sp = f"{spread[k]:.4f}" if k in spread else ""
            lines.append(f"{name:32s} {k:27s} {a28:+18.4f} {a07:+18.4f} {m:+12.4f} [{lo:+.4f},{hi:+.4f}] {sp:>20s} {dup:>21s}")

PT = [("Temporal Affinity", "P_taf_s0", "P07_taf_s0"), ("Attention", "P_attn_s0", "P07_attn_s0"),
      ("Temporal Affinity, multi-scale", "P_taf_ms_s0", "P07_taf_ms_s0"), ("Second date alone", "P_sept28_s0", "P_oct07_s0")]
SPREAD = {n: [(f"{r28[:-1]}{s}", f"P_sept02_s{s}") for s in (0, 1, 2)] for n, r28, _ in PT[:3]}
for prompt in ("jitter", "centre"):
    block("POINT heads", P, ("P_sept02_s0", "amp"), PT, prompt, SPREAD)
BX = [("Attention", "attn", "B07_attn_s0"), ("Temporal Affinity", "F6_taf_s0", "B07_taf_s0")]
SPB = {"Attention": [("attn", "B1_sept02_s0"), ("F5_attn_s1", "B1_sept02_s1"), ("F5_attn_s2", "B1_sept02_s2")]}
block("BOX heads", B, ("B1_sept02_s0", "amp"), BX, "jitter", SPB)
lines.append("\nSpill in percentage points (lower is better). 'random inner point' = jitter, 'centre point' = centre. Seed spread = standard deviation over seeds 0-2 of the Sept 28 version's gain over Sept 2 alone.")
open(os.path.join(R, "gate_oct07_val.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n"); print("\n".join(lines))
