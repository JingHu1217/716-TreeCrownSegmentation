"""Rescore saved automatic-mode outlines (results\\auto_dates\\outlines\\<split>__<run>__<variant>__g<step>\\) with the pair list in
tiles\\touching_pairs.csv (Jing's list since 2026-12-02). No GPU. 2026-12-02.

Per tile (as before): Jing's score_tile + pair_scores, taken unchanged from her tool/auto_cues.py
   -> results\\auto_jing\\<split>__<run>__<variant>__g<step>.csv  (same columns as results\\auto_dates\\*.csv; reports read either)
Per pair, one row per touching pair per tile:
   zone, tile, crown_a, crown_b, same_species, species_a, species_b, smaller_area_m2, run, seed, grid, variant, outcome,
   n_grid_points_a, n_grid_points_b
   outcome: separated / merged (as pair_scores: each crown's own outline = the outline covering >= 50% of it) /
            missed_insufficient (some crown has < 50% covered by all outlines together) / missed_fragmented (otherwise)
   grid = click spacing in m (1.6 / 0.8); n_grid_points = grid clicks inside the crown (5 cm crown map)
   -> results\\auto_jing\\pairs\\<dir>.csv.gz, merged into results\\auto_jing\\pairs_<split>.csv.gz
Check: summed per-pair outcomes must equal pair_scores' per-tile counts (asserted).
Usage: python second_date\\automatic\\rescore_pairs.py [--split test] [--only P_taf_s0__normal__g32,...]
"""
import os, ast, glob, argparse, numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); ap.add_argument("--only", default="")
a = ap.parse_args()
ROOT = os.environ.get("TREECROWN_ROOT", r"D:\QuebecTrees"); TILES = os.path.join(ROOT, "tiles"); SRC = os.path.join(ROOT, "results", "auto_dates", "outlines")
OUT = os.path.join(ROOT, "results", "auto_jing"); os.makedirs(os.path.join(OUT, "pairs"), exist_ok=True)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "pipeline", "step5_run_automatic_mode.py"), encoding="utf-8").read(); tree = ast.parse(src)
from scipy.optimize import linear_sum_assignment
exec("\n\n".join(ast.get_source_segment(src, n) for n in tree.body if getattr(n, "name", None) in {"score_tile", "pair_scores"}))
TP = pd.read_csv(os.path.join(TILES, "touching_pairs.csv")); PAIRS = {z: g for z, g in TP.groupby("zone")}
tiles = pd.read_csv(os.path.join(TILES, "tiles.csv")); tl = tiles[tiles.split == a.split]

dirs = sorted(d for d in os.listdir(SRC) if d.startswith(a.split + "__"))
if a.only: dirs = [d for d in dirs if d.split("__", 1)[1] in a.only.split(",")]
cache = {}
for d in dirs:
    fo = os.path.join(OUT, d + ".csv"); fp = os.path.join(OUT, "pairs", d + ".csv.gz")
    if os.path.exists(fo) and os.path.exists(fp): continue
    _, rs, variant, gs = d.split("__"); g = int(gs[1:]); run, seed = rs.rsplit("_s", 1)
    pts = np.stack(np.meshgrid(np.arange(g // 2, 1024, g), np.arange(g // 2, 1024, g)), -1).reshape(-1, 2)
    res, rows = [], []
    for t in tl.itertuples():
        f = os.path.join(SRC, d, f"z{t.zone}_{t.tile}.npz")
        if not os.path.exists(f): continue
        if (t.zone, t.tile) not in cache: cache[(t.zone, t.tile)] = np.load(os.path.join(TILES, f"z{t.zone}", t.tile + ".npz"))["crown_id"].astype(np.int64)
        cid = cache[(t.zone, t.tile)]; cid512 = cid[1::2, 1::2]
        lab = np.load(f)["outlines"].astype(np.int64)
        r_ = score_tile(lab, cid512); r_.update(pair_scores(lab, cid512, t.zone)); r_.update(zone=t.zone, tile=t.tile); res.append(r_)
        # per pair, same rules as pair_scores
        border = set(np.unique(np.concatenate([cid512[0], cid512[-1], cid512[:, 0], cid512[:, -1]])).tolist())
        ids = set(np.unique(cid512).tolist()) - border - {0}
        P = PAIRS.get(t.zone)
        if P is None or not ids: continue
        P = P[P.cid_a.isin(ids) & P.cid_b.isin(ids) & P.pair_type.isin(["mixed", "same"])]
        gcnt = np.bincount(cid512.ravel(), minlength=cid512.max() + 1)
        m = (cid512 > 0) & (lab > 0)
        key, inter = np.unique(cid512[m] * 100000 + lab[m], return_counts=True)
        own = {}
        for k, it in zip(key, inter):
            gg, p = k // 100000, k % 100000
            if gg in ids and it >= 0.5 * gcnt[gg]: own[gg] = p
        covered = np.bincount(cid512[m], minlength=len(gcnt))
        npts = np.bincount(cid[pts[:, 1], pts[:, 0]], minlength=cid.max() + 1)
        for ca, cb, la, lb, pt in zip(P.cid_a, P.cid_b, P.label_a, P.label_b, P.pair_type):
            if ca in own and cb in own: out = "separated" if own[ca] != own[cb] else "merged"
            else: out = "missed_insufficient" if min(covered[ca] / gcnt[ca], covered[cb] / gcnt[cb]) < 0.5 else "missed_fragmented"
            rows.append(dict(zone=t.zone, tile=t.tile, crown_a=int(ca), crown_b=int(cb), same_species=int(pt == "same"), species_a=la, species_b=lb,
                             smaller_area_m2=round(min(gcnt[ca], gcnt[cb]) * 0.01, 3), run=run, seed=int(seed), grid=g * 0.05, variant=variant,
                             outcome=out, n_grid_points_a=int(npts[ca]), n_grid_points_b=int(npts[cb])))
    R = pd.DataFrame(res); Q = pd.DataFrame(rows)
    for typ, s in (("diff", 0), ("same", 1)):                        # consistency with Jing's pair_scores
        q = Q[Q.same_species == s]
        assert len(q) == R[f"pairs_{typ}"].sum() and (q.outcome == "separated").sum() == R[f"sep_{typ}"].sum() \
            and (q.outcome == "merged").sum() == R[f"mrg_{typ}"].sum(), d
    R.to_csv(fo, index=False); Q.to_csv(fp, index=False)
    print(f"{d}: pairs {len(Q)} (different {int((Q.same_species == 0).sum())}, same {int(Q.same_species.sum())}) | "
          + " ".join(f"{k} {v / len(Q) * 100:.1f}" for k, v in Q.outcome.value_counts().items()), flush=True)
allp = sorted(glob.glob(os.path.join(OUT, "pairs", a.split + "__*.csv.gz")))
pd.concat([pd.read_csv(f) for f in allp]).to_csv(os.path.join(OUT, f"pairs_{a.split}.csv.gz"), index=False)
print(f"merged {len(allp)} runs -> {os.path.join(OUT, f'pairs_{a.split}.csv.gz')}")
