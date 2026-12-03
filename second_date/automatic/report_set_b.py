"""Automatic-mode report on Jing's touching-pair list (per-tile scores and per-pair outcomes in results_paper/set_b/, written by second_date/automatic/rescore_pairs.py). 2026-12-02.
Second date vs controls (with F1), Temporal Affinity trained on Sept 2 twice (capacity control), fusion methods,
late fusion, Oct 7 (validation only). Mean ± std over seeds 0-2; differences = seed-averaged pooled rates,
95% range from 5,000 resamples of tiles.  Usage: python second_date\\automatic\\report_set_b.py --split test  -> results_paper/set_b/paper_auto_<split>.txt
"""
import os, argparse, numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); a = ap.parse_args()
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results_paper", "set_b"); rng = np.random.default_rng(0)   # repo copy of the scores
PAIRS = pd.read_csv(os.path.join(D, f"pairs_{a.split}.csv.gz"))

def tilecounts(run, v, g):
    """Per-tile counts for one run/variant/grid and seed: pairs, separated, merged, missed (insufficient / fragmented)
    for all / different / same species, plus tp, pred, gt for F1. None if not available."""
    out = []
    for s in (0, 1, 2):
        f = os.path.join(D, "per_tile", f"{a.split}__{run}_s{s}__{v}__g{g}.csv")
        if not os.path.exists(f): return None
        T = pd.read_csv(f).set_index(["zone", "tile"])[["tp", "pred", "gt"]]
        q = PAIRS[(PAIRS.run == run) & (PAIRS.seed == s) & (PAIRS.variant == v) & (np.isclose(PAIRS.grid, g * 0.05))]
        for typ, sel in (("all", q), ("diff", q[q.same_species == 0]), ("same", q[q.same_species == 1])):
            c = pd.crosstab([sel.zone, sel.tile], sel.outcome).reindex(columns=["separated", "merged", "missed_insufficient", "missed_fragmented"], fill_value=0)
            c.columns = [f"{k}_{typ}" for k in ("sep", "mrg", "ins", "frag")]; c[f"n_{typ}"] = c.sum(axis=1)
            T = T.join(c, how="left")
        out.append(T.fillna(0))
    return out

def rates(T, typ="all"):
    n = T[f"n_{typ}"].sum(); r = {k: T[f"{k}_{typ}"].sum() / n for k in ("sep", "mrg", "ins", "frag")}
    r["mis"] = r["ins"] + r["frag"]; return r
def f1(T): return 2 * T["tp"].sum() / (T["pred"].sum() + T["gt"].sum())
MEAS = [("separated", "sep", "all"), ("merged", "mrg", "all"), ("missed", "mis", "all"), ("  not enough covered", "ins", "all"), ("  in pieces", "frag", "all"),
        ("sep. diff sp.", "sep", "diff"), ("sep. same sp.", "sep", "same"), ("merged same sp.", "mrg", "same")]
def value(T, k, typ):
    if k == "F1": return f1(T)
    return rates(T, typ)[k]
def col(T, k, typ):   # per-tile numerator and denominator
    if k == "F1": return 2 * T["tp"], T["pred"] + T["gt"]
    num = T[f"ins_{typ}"] + T[f"frag_{typ}"] if k == "mis" else T[f"{k}_{typ}"]
    return num, T[f"n_{typ}"]
def diff(A, B, k, typ):
    na, da = col(A, k, typ); nb, db = col(B, k, typ)
    idx = A.index.intersection(B.index); na, da, nb, db = (x.reindex(idx).values for x in (na, da, nb, db))
    bt = rng.integers(0, len(idx), (5000, len(idx)))
    m = na[bt].sum(1) / da[bt].sum(1) - nb[bt].sum(1) / db[bt].sum(1)
    return 100 * (na.sum() / da.sum() - nb.sum() / db.sum()), 100 * np.percentile(m, 2.5), 100 * np.percentile(m, 97.5)

MODELS = [("Sept 2 alone", "P_sept02", "normal"), ("Sept 28 alone", "P_sept28", "normal"),
          ("Sept 2 + Sept 28 (Temporal Affinity)", "P_taf", "normal"),
          ("  copy test (Sept 2 copy at use time)", "P_taf", "dup"), ("  another tile's Sept 28", "P_taf", "other"),
          ("Temporal Affinity TRAINED on Sept 2 twice", "P_taf_copy", "normal"),
          ("Average", "P_avg", "normal"), ("Join", "P_concat", "normal"), ("Difference", "P_diff", "normal"), ("Attention", "P_attn", "normal"),
          ("Temporal Affinity, multi-scale", "P_taf_ms", "normal"), ("Temporal Affinity + teaching loss", "P_taf_aux", "normal"),
          ("Late fusion (outputs averaged)", "L_late", "normal"),
          ("Sept 2 + Oct 7 (Temporal Affinity)", "P07_taf", "normal"), ("  Oct 7 copy test (Sept 2 copy at use time)", "P07_taf", "dup"),
          ("  another tile's Oct 7", "P07_taf", "other")]
METHODS = [n for n, _, _ in MODELS[6:13]]
COMPARE = [("Sept 2 + Sept 28 (Temporal Affinity)", "Sept 2 alone"), ("Sept 2 + Sept 28 (Temporal Affinity)", "Temporal Affinity TRAINED on Sept 2 twice"),
           ("Temporal Affinity TRAINED on Sept 2 twice", "Sept 2 alone"), ("Sept 2 + Sept 28 (Temporal Affinity)", "  copy test (Sept 2 copy at use time)"),
           ("Sept 2 + Sept 28 (Temporal Affinity)", "  another tile's Sept 28"),
           ("Sept 2 + Oct 7 (Temporal Affinity)", "Sept 2 alone"), ("Sept 2 + Oct 7 (Temporal Affinity)", "Sept 2 + Sept 28 (Temporal Affinity)"),
           ("Sept 2 + Oct 7 (Temporal Affinity)", "  Oct 7 copy test (Sept 2 copy at use time)")]
L = [f"Automatic mode, {a.split.upper()}, Jing's touching-pair list (tiles\\touching_pairs.csv). Settings as Jing's R0f: tau 0.5, stability 0.7. "
     "Point-trained heads; second date Sept 28 unless noted. Percent of touching pairs; F1 of crowns found (IoU >= 0.5)."]
for g in (32, 16):
    AV = {}
    L.append(f"\n=== Clicks every {g * 0.05:.1f} m: mean ± std over seeds 0-2 ===")
    L.append(f"{'model':42s}" + "".join(f"{n.strip():>21s}" for n, _, _ in MEAS) + f"{'F1':>21s}")
    for name, run, v in MODELS:
        ts = tilecounts(run, v, g)
        if ts is None: L.append(f"{name:42s}  (not run on this split)"); continue
        AV[name] = sum(t.reindex(ts[0].index) for t in ts) / 3
        vals = np.array([[value(t, k, typ) for _, k, typ in MEAS] + [f1(t)] for t in ts]) * 100
        L.append(f"{name:42s}" + "".join(f"{m:14.1f} ± {s:4.1f}" for m, s in zip(vals.mean(0), vals.std(0, ddof=1))))
    L.append(f"  Differences, percentage points [95% range over tiles], seed-averaged:")
    pairs_ = COMPARE + [(n, "Sept 2 alone") for n in METHODS] + [(n, "Sept 2 + Sept 28 (Temporal Affinity)") for n in METHODS]
    for A, B in pairs_:
        if A not in AV or B not in AV: continue
        parts = [f"{n.strip()} {m:+.1f} [{lo:+.1f},{hi:+.1f}]" for n, k, typ in (MEAS[:3] + MEAS[5:7] + [("F1", "F1", "all")]) for m, lo, hi in [diff(AV[A], AV[B], k, typ)]]
        L.append(f"  {A.strip()} minus {B.strip()}: " + "; ".join(parts))
L.append("\n=== Crown-level precision / recall / F1 (IoU >= 0.5), mean (std) over seeds 0-2 ===")
for g in (32, 16):
    for name, run, v in MODELS:
        ts = tilecounts(run, v, g)
        if ts is None: continue
        pr = np.array([[t["tp"].sum() / t["pred"].sum(), t["tp"].sum() / t["gt"].sum(), f1(t)] for t in ts])
        L.append(f"  {g * 0.05:.1f} m  {name.strip():44s}" + "".join(f"  {k} {m:.3f} ({s:.3f})" for k, m, s in zip(("P", "R", "F1"), pr.mean(0), pr.std(0, ddof=1))))
n = PAIRS[(PAIRS.run == "P_sept02") & (PAIRS.seed == 0) & np.isclose(PAIRS.grid, 1.6)]
L.append(f"\nTouching pairs: {len(n)} ({int((n.same_species == 0).sum())} different species, {int(n.same_species.sum())} same). "
         "missed = some crown of the pair has no outline covering >= 50% of it: 'not enough covered' = all outlines together cover < 50% of a crown; "
         "'in pieces' = >= 50% covered but by no single outline.")
fo = os.path.join(D, f"paper_auto_{a.split}.txt"); open(fo, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
