"""Usage (from the code folder): python ..\tool\oracle_split.py   (needs the R0f pilot outlines)
Oracle check for idea B (learned split critic). Validation tiles only.
Starts from the saved R0f outlines (fine-tuned head, grid clicks, tau 0.5 / stab 0.7).
For every outline, make a proposed cut (same rules as R6 / looser variants). The ORACLE keeps a cut only if the
labels say it helps (more touching pairs separated; tie -> fewer merged). Its result = best a perfect critic could do.
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "data")
src = open(os.path.join(HERE, "auto_cues.py"), encoding="utf-8").read()
src = src[:src.index("tiles = pd.read_csv(")]
sys.argv = ["auto_cues.py", "--root", ROOT, "--runs", "R0", "--pilot"]
g = dict(__file__=os.path.join(HERE, "auto_cues.py"), __name__="auto_cues_lib"); exec(compile(src, "auto_cues.py", "exec"), g)
globals().update({k: v for k, v in g.items() if not k.startswith("__")})
import numpy as np, pandas as pd

tiles = pd.read_csv(os.path.join(TILES, "tiles.csv")); val = tiles[tiles.split == "val"].drop_duplicates(["zone", "tile"])
_tp = pd.read_csv(os.path.join(TILES, "touching_pairs.csv")); g["PAIRS"] = {z: d for z, d in _tp.groupby("zone")}
g["PRIOR"] = PRIOR = json.load(open(os.path.join(OUT, "size_prior.json")))
OUTL = os.path.join(OUT, "pilot_outlines")             # saved R0f outlines from QUICK_CHECK_AUTO_CUES.bat

VARIANTS = {   # name: (marker distance r in m, only suspicious outlines?, smallest piece allowed)
    "sel":   (1.2, True,  "A_min"),      # = R6 proposals
    "all":   (1.2, False, "A_min"),      # every outline with 2+ markers
    "loose": (0.8, False, "quarter"),    # more markers, small pieces allowed
}


def propose(lab, G, tops, r_m, selective, guard):
    """Yield (outline id, slice, mask, pieces) for each outline that gets a proposed cut."""
    r = max(int(round(r_m / PX)), 2); A = PRIOR; amin = A["A_min"] if guard == "A_min" else 0.25 * A["A_min"]
    top_img = np.zeros((S, S), bool)
    if len(tops): top_img[tops[:, 1].astype(int).clip(0, S - 1), tops[:, 0].astype(int).clip(0, S - 1)] = True
    for idx, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None: continue
        sl = tuple(slice(max(s.start - 2, 0), min(s.stop + 2, S)) for s in sl)
        m = lab[sl] == idx; area = m.sum()
        if selective and not suspicious(m, area, A): continue
        dt = ndi.distance_transform_edt(m)
        pk = (dt == ndi.maximum_filter(dt, size=2 * r + 1)) & (dt >= 0.35 * A["r_med"]) & m
        markers = [tuple(x) for x in np.argwhere(pk)] + [tuple(x) for x in np.argwhere(top_img[sl] & m)]
        keep = []
        for mk in sorted(markers, key=lambda q: -dt[q]):
            if all((mk[0] - k[0]) ** 2 + (mk[1] - k[1]) ** 2 >= r * r for k in keep): keep.append(mk)
        if len(keep) < 2: continue
        surf = 1 - dt / max(dt.max(), 1) + G[sl]
        cost = (255 * surf / max(surf.max(), 1e-6)).astype(np.uint8)
        mk = np.zeros(m.shape, np.int16); mk[~m] = len(keep) + 1
        for j, q in enumerate(keep, 1): mk[q] = j
        ws = ndi.watershed_ift(cost, mk)
        pieces = [p for p in ((ws == j) & m for j in range(1, len(keep) + 1)) if p.sum()]
        if len(pieces) < 2 or min(p.sum() for p in pieces) < amin: continue
        yield idx, sl, m, pieces


def apply(lab, idx, sl, m, pieces):
    out = lab.copy(); nxt = out.max() + 1
    for p in pieces[1:]: out[sl][p] = nxt; nxt += 1
    return out


def tot(ps): return ps["sep_diff"] + ps["sep_same"], ps["mrg_diff"] + ps["mrg_same"]


rows = {k: [] for k in ["R0f"] + [f"{v}_{w}" for v in VARIANTS for w in ("blind", "oracle")]}
stats = {v: dict(proposed=0, helped=0, hurt=0, neutral=0) for v in VARIANTS}
t0 = time.time()
for t in val.itertuples():
    tile = np.load(os.path.join(TILES, f"z{t.zone}", t.tile + ".npz"))
    cid = tile["crown_id"][1::2, 1::2].astype(np.int64)
    lab0 = np.load(os.path.join(OUTL, f"R0f_z{t.zone}_{t.tile}.npz"))["outlines"].astype(np.int64)
    L = luminance(rgb_small(tile)); G = gap_map(L, 15); tops = treetops(L, G, 1.2, 0.5)

    def rec(name, lab):
        r_ = score_tile(lab, cid); r_.update(pair_scores(lab, cid, t.zone)); r_["tile"] = t.tile; rows[name].append(r_)
    rec("R0f", lab0)
    base = tot(pair_scores(lab0, cid, t.zone))
    for v, (r_m, sel, guard) in VARIANTS.items():
        blind, orac = lab0.copy(), lab0.copy()
        for idx, sl, m, pieces in propose(lab0, G, tops, r_m, sel, guard):
            stats[v]["proposed"] += 1
            blind = apply(blind, idx, sl, m, pieces)
            s1, m1 = tot(pair_scores(apply(lab0, idx, sl, m, pieces), cid, t.zone))   # effect of this cut alone
            if s1 > base[0] or (s1 == base[0] and m1 < base[1]): stats[v]["helped"] += 1; orac = apply(orac, idx, sl, m, pieces)
            elif s1 < base[0]: stats[v]["hurt"] += 1
            else: stats[v]["neutral"] += 1
        rec(f"{v}_blind", blind); rec(f"{v}_oracle", orac)
    print(f"{t.zone} {t.tile} done [{(time.time() - t0) / 60:.1f} min]", flush=True)

res = pd.DataFrame([dict(run=k, **summarise(v)) for k, v in rows.items()])
cols = ["run", "separated", "merged_pairs", "separated_diff", "merged_diff", "separated_same", "merged_same", "F1", "touching_pairs"]
res = res[cols]; res["missed"] = 1 - res.separated - res.merged_pairs
res.to_csv(os.path.join(OUT, "oracle_summary.csv"), index=False)
print(res.round(3).to_string(index=False)); print(json.dumps(stats, indent=1))
