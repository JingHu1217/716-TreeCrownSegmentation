"""Tables 4 and 5, Fig. 5 and Fig. 6 numbers (paper numbering): what happens to each pair when the point spacing
goes from 1.6 m to 0.8 m (same trained decoder; pooled over the three training runs).

Needs results_paper/pair_outcomes.csv (01_pair_outcomes.py).
Writes results_paper/pairs_long.csv (one row per pair and run) and prints all numbers used in Section V.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import OUT, TILES
from pair_evaluation_rules import reference, TEST, CROWNS

d = pd.read_csv(os.path.join(OUT, "pair_outcomes.csv"), keep_default_na=False)
long = pd.concat([pd.DataFrame(dict(tile=d.tile, a=d.a, b=d.b, run=s, c=d[f"c{s}"], f=d[f"f{s}"],
                                    why=d[f"c{s}_why"], why_f=d[f"f{s}_why"], same=d.same, size=d["size"],
                                    min_area=d.min_area)) for s in range(3)], ignore_index=True)
long["state"] = np.where(long.c == "missed", "missed-" + long.why, long.c)
long.to_csv(os.path.join(OUT, "pairs_long.csv"), index=False)
pct = lambda x: round(100 * x, 1)

print("== Table IV: outcome at 0.8 m by state at 1.6 m (pooled, n = pair observations) ==")
T = pd.crosstab(long.state, long.f); print(pd.concat([T.sum(1).rename("n"), (100 * T.div(T.sum(1), axis=0)).round(1)], axis=1))
print("\n== share that became separated, by pair type ==")
for name, col in [("species (0 = mixed, 1 = same)", "same"), ("size of smaller crown", "size")]:
    for st in ["missed", "merged"]:
        y = long[long.c == st]
        print(f"{st:7s} by {name}:", y.groupby(col).f.apply(lambda f: pct((f == "separated").mean())).to_dict())

print("\n== bootstrap over the 33 test tiles (1,000 resamples), 95% CI ==")
def stats(x):
    r = {k: np.mean([(g.f == k).mean() - (g.c == k).mean() for _, g in x.groupby("run")]) for k in ["separated", "merged", "missed"]}
    r["missed_fixed"] = ((x.c == "missed") & (x.f == "separated")).sum() / (x.c == "missed").sum()
    r["merged_fixed"] = ((x.c == "merged") & (x.f == "separated")).sum() / (x.c == "merged").sum()
    return r
rng = np.random.default_rng(0); groups = {t: g for t, g in long.groupby("tile")}; tiles = list(groups)
B = pd.DataFrame([stats(pd.concat([groups[t] for t in rng.choice(tiles, len(tiles))])) for _ in range(1000)])
print(pd.concat([pd.Series(stats(long), name="estimate"), B.quantile([0.025, 0.975]).T], axis=1).mul(100).round(1))

print("\n== differences between groups of pairs: tile and 2x2-tile-block bootstrap (2,000 resamples), percentage points ==")
long["block"] = long.tile.str.slice(1, 3).astype(int).floordiv(2).astype(str) + "_" + long.tile.str.slice(5, 7).astype(int).floordiv(2).astype(str)
long["sep"] = (long.f == "separated").astype(float)
def contrasts(x):
    g = lambda m: 100 * x.sep[m].mean()
    unc = x.state == "missed-insufficient"; frg = x.state == "missed-fragmented"; mis = x.c == "missed"; mrg = x.c == "merged"
    return dict(undercovered_minus_fragmented=g(unc) - g(frg), missed_minus_merged=g(mis) - g(mrg),
                merged_diff_minus_same=g(mrg & (x.same == 0)) - g(mrg & (x.same == 1)),
                missed_diff_minus_same=g(mis & (x.same == 0)) - g(mis & (x.same == 1)))
print("estimate:", {k: round(v, 1) for k, v in contrasts(long).items()})
rng2 = np.random.default_rng(0)
for unit in ["tile", "block"]:
    grp_ = {k: v for k, v in long.groupby(unit)}; keys = list(grp_)
    Bc = pd.DataFrame([contrasts(pd.concat([grp_[k] for k in rng2.choice(keys, len(keys))])) for _ in range(2000)])
    print(unit, len(keys), {k: (round(np.percentile(Bc[k], 2.5), 1), round(np.percentile(Bc[k], 97.5), 1)) for k in Bc})

print("\n== exact counts (summed over the three runs) ==")
into = long[(long.c != "merged") & (long.f == "merged")]
print("became merged:", len(into), "(from separated:", (into.c == "separated").sum(), ", from missed:", (into.c == "missed").sum(), ")",
      "same-species share:", pct(into.same.mean()), "% (from separated", pct(into[into.c == "separated"].same.mean()), "%, from missed", pct(into[into.c == "missed"].same.mean()), "%)")
print("merged -> separated:", ((long.c == "merged") & (long.f == "separated")).sum(), "; merged -> missed:", ((long.c == "merged") & (long.f == "missed")).sum())
mo = long[long.c == "merged"]; print("same-species share of merged observations at 1.6 m:", pct(mo.same.mean()), "% (all pairs:", pct(d.same.mean()), "%)")
rm = long[long.f == "missed"]; print("missed at 0.8 m:", len(rm), "of which fragmented:", (rm.why_f == "fragmented").sum())
print("missed type by size at 1.6 m:\n", pd.crosstab(long[long.c == "missed"]["size"], long[long.c == "missed"].why))

print("\n== Fig. 6: separated at 0.8 m by area of the smaller crown (m2) ==")
long["bin"] = pd.cut(long.min_area, [0, 2, 4, 6, 10, 1e9], labels=["<2", "2-4", "4-6", "6-10", ">10"])
for st in ["missed", "merged"]:
    y = long[long.c == st]
    print(st, y.groupby("bin", observed=False).f.apply(lambda f: pct((f == "separated").mean())).to_dict(), "n =", y.groupby("bin", observed=False).size().to_dict())
print("all pairs, separated 1.6 -> 0.8:", long.groupby("bin", observed=False).apply(lambda g: (pct((g.c == "separated").mean()), pct((g.f == "separated").mean())), include_groups=False).to_dict())

print("\n== per tile ==")
pt = long.groupby(["tile", "run"]).apply(lambda g: (g.f == "separated").mean() - (g.c == "separated").mean(), include_groups=False).groupby("tile").mean()
print(f"tiles improved: {(pt > 0).sum()} of {len(pt)}; median gain {pct(pt.median())} points")
pt.rename("gain").to_csv(os.path.join(OUT, "per_tile_gain.csv"))

print("\n== Table V: by species combination (pairs with >= 100 occurrences) ==")
lab = CROWNS.label; grp = CROWNS.group
def combo(a, b):
    return lab[a] if lab[a] == lab[b] else "mixed: " + "-".join(sorted([grp[a], grp[b]]))
long["combo"] = [combo(a, b) for a, b in zip(long.a, long.b)]
V = long.groupby("combo").apply(lambda t: pd.Series(dict(
    n=len(t) / 3, sep16=pct((t.c == "separated").mean()), sep08=pct((t.f == "separated").mean()),
    mer16=pct((t.c == "merged").mean()), mer08=pct((t.f == "merged").mean()),
    missed_fixed=pct(((t.c == "missed") & (t.f == "separated")).sum() / max(1, (t.c == "missed").sum())),
    merged_fixed=pct(((t.c == "merged") & (t.f == "separated")).sum() / max(1, (t.c == "merged").sum())))), include_groups=False)
V = V[V.n >= 100].sort_values("n", ascending=False); print(V.to_string()); V.to_csv(os.path.join(OUT, "table_species.csv"))

print("\n== grid points inside crowns (run 0) ==")
def points_per_crown(step):
    g = np.arange(16, 1024, step); res = {}
    for tile in TEST:
        cid = reference(tile, step=1); v = np.bincount(cid[np.ix_(g, g)].ravel(), minlength=cid.max() + 1)
        res.update({(tile, c): v[c] for c in np.unique(cid)})
    return res
p16, p08 = points_per_crown(32), points_per_crown(16)
from pair_evaluation_rules import crown_states, outlines, reference as ref10
unc = []
for tile in TEST:
    st = crown_states(outlines("R0f_test", tile), ref10(tile))
    unc += [(tile, c) for c, (s, _) in st.items() if s == "insufficient"]
r0 = d[(d.c0 == "missed") & (d.c0_why == "insufficient")]
unc_pairs = {(t, c) for t, a, b in zip(r0.tile, r0.a, r0.b) for c in (a, b) if (t, c) in set(unc)}
z = np.array([p16[k] for k in unc_pairs]); z8 = np.array([p08[k] for k in unc_pairs])
print(f"crowns with insufficient coverage in missed pairs at 1.6 m: {len(z)}; with no grid point: {pct((z == 0).mean())}%; median points 1.6 m {np.median(z):.0f}, 0.8 m {np.median(z8):.0f}")
m0 = d[d.c0 == "merged"]
both = lambda P: np.mean([(P[(t, a)] > 0) and (P[(t, b)] > 0) for t, a, b in zip(m0.tile, m0.a, m0.b)])
print(f"merged pairs at 1.6 m where both crowns contain a point: 1.6 m {pct(both(p16))}%, 0.8 m {pct(both(p08))}%")
