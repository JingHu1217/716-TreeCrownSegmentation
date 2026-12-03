"""Boundary-focused scoring of the existing heads (no training). 2026-11-18.

Re-runs inference with the saved heads on the cached features and scores, per whole crown A and per touching
neighbour B (definitions follow section 2.2 of the Nov 10 report):
  shared border      = A's true edge within 10 cm (2 px) of B
  shared edge score  = F-score of: share of the shared border matched by a predicted edge within tol, and
                       share of the predicted edge within 50 cm of the shared border that lies within tol of A's true edge
                       (tol = 5 / 10 / 20 cm -> columns f1 / f2 / f4; r2, p2 are the two parts at 10 cm)
  spill              = part of A's predicted outline lying inside B, as % of A's true size
Also per crown: IoU and whole-outline edge score at 5 / 10 / 20 cm.

Models: plain SAM, Jing's Sept 2 and Sept 28 heads (repo weights\\), late fusion, and the Part B fusion heads
(results\\F5_attn, F6b_taf_aux, F7_taf_ms). Prompts: the fixed boxes (tight, jitter) from features\\eval_prompts.pt,
plus one interior point per crown (farthest from the edge) as a prompt-transfer side check (heads were trained on boxes):
point1 = single-mask output, point3 = best of SAM's three masks by its own predicted score.
Swap test (fusion heads only): the second date is replaced by a copy of Sept 2 ("dup") or by the Sept 28 features of
another tile of the same split ("other").
sept02 / "amp" = the Sept 2 head run with the same mixed precision as the fusion heads (train_fusion.evaluate); it is the
paired reference for the fusion heads. sept02 / "normal" is full precision, as in late_fusion.py.

Usage (run from the data folder TREECROWN_ROOT so sam2.1_b.pt is found):
  python second_date\\supplement\\boundary_scoring.py REPO [ROOT] [--splits val,test]
Output: ROOT\\results\\boundary_scoring\\<split>__<model>__<variant>__{pairs,crowns}.csv   (finished files are skipped)
The Fusion class is taken from REPO\\second_date\\train_fusion.py at run time, so it is the trained definition.
"""
import os, sys, re, copy, time, hashlib, argparse
import numpy as np, pandas as pd, torch, cv2, geopandas as gpd

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("root", nargs="?", default=os.environ.get("TREECROWN_ROOT", r"D:\QuebecTrees"))
ap.add_argument("--splits", default="val")
ap.add_argument("--runs", default="", help="extra heads: comma list of results/<run> folders (added 2026-11-18 for seed runs)")
ap.add_argument("--only_runs", action="store_true", help="score only the heads given in --runs")
ap.add_argument("--points", action="store_true", help="point-trained heads: prompts centre/jitter from features/eval_points.pt, output in boundary_scoring_points (added 2026-11-18)")
ap.add_argument("--max_tiles", type=int, default=0, help="debug: only the first N tiles (nothing is written)")
a = ap.parse_args()
sys.path.insert(0, os.path.join(a.repo, "second_date"))
import torch.nn as nn, torch.nn.functional as F
from samcore import load_sam, to_masks, _boundary, score

ROOT = a.root
TILES, FEAT, RES = (os.path.join(ROOT, d) for d in ("tiles", "features", "results"))
OUT = os.path.join(RES, "boundary_scoring_points" if a.points else "boundary_scoring"); os.makedirs(OUT, exist_ok=True)
DEV = "cuda"
AMP = dict(device_type="cuda", dtype=torch.bfloat16)

src = open(os.path.join(a.repo, "second_date", "train_fusion.py"), encoding="utf-8").read()
m = re.search(r"^class Fusion\(nn\.Module\):.*?(?=^# -{10,} data)", src, re.S | re.M)
exec(m.group(0))                                                    # defines Fusion exactly as trained

sam = load_sam("sam2.1_b.pt", DEV)
PE = sam.sam_prompt_encoder.get_dense_pe()

def head(path):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    dec = copy.deepcopy(sam.sam_mask_decoder); dec.load_state_dict(ck["decoder"])
    fus = None
    if ck.get("fusion") is not None and "args" in ck and ck["args"]["fusion"] != "none":
        fine = bool(ck["args"].get("fine"))                         # 0.2 m grid heads (added 2026-11-19): block acts on hr0 only
        fus = (Fusion(ck["args"]["fusion"], C=32) if fine else Fusion(ck["args"]["fusion"])).to(DEV)
        fus.load_state_dict(ck["fusion"]); fus.eval(); fus.fine = fine
    return dec.to(DEV).eval(), fus

W = os.path.join(a.repo, "weights")
MODELS = {  # name: (kind, decoder(s), fusion)
    "plain_sept02": ("single", "sept02", sam.sam_mask_decoder, None),
    "sept02": ("single", "sept02", head(os.path.join(W, "sam_head_sept02.pt"))[0], None),
    "sept28": ("single", "sept28", head(os.path.join(W, "sam_head_sept28.pt"))[0], None),
}
MODELS["late"] = ("late", ("sept02", "sept28"), (MODELS["sept02"][2], MODELS["sept28"][2]), None)
for name, run in (("attn", "F5_attn"), ("taf_aux", "F6b_taf_aux"), ("taf_ms", "F7_taf_ms")):
    d, f = head(os.path.join(RES, run, "best.pt")); MODELS[name] = ("fusion", "sept28", d, f)
CONFIGS = [(n, "normal") for n in MODELS] + [("sept02", "amp")] + [(n, v) for n in ("attn", "taf_aux", "taf_ms") for v in ("dup", "other")]
EXTRA = []
for run in [r for r in a.runs.split(",") if r]:
    d, f = head(os.path.join(RES, run, "best.pt"))
    args_ = torch.load(os.path.join(RES, run, "best.pt"), map_location="cpu", weights_only=False)["args"]
    main = args_["main"]; assert f is None or main == "sept02", run       # fusion heads: Sept 2 is always the main date
    MODELS[run] = ("fusion", args_.get("second", "sept28"), d, f) if f is not None else ("single", main, d, None)  # 2026-12-01: second date from the head's args
    EXTRA += [(run, v) for v in (("normal", "dup", "other") if f is not None else ("amp",))]
for s_ in (0, 1, 2):                                                # late fusion from the point-trained single-date heads
    for d2, nm in (("sept28", "P_late"), ("oct07", "P_late_oct07")):   # oct07 added 2026-12-01
        if a.points and f"P_sept02_s{s_}" in MODELS and f"P_{d2}_s{s_}" in MODELS:
            MODELS[f"{nm}_s{s_}"] = ("late", ("sept02", d2), (MODELS[f"P_sept02_s{s_}"][2], MODELS[f"P_{d2}_s{s_}"][2]), None)
            EXTRA.append((f"{nm}_s{s_}", "normal"))
CONFIGS = EXTRA if a.only_runs else CONFIGS + EXTRA
PTYPES = ("centre", "jitter") if a.points else ("tight", "jitter", "point1", "point3")
TOLS = (1, 2, 4)
KERN = {t: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * t + 1, 2 * t + 1)) for t in (1, 2, 4, 10)}
CONIFER = {"ABBA", "THOC", "Picea", "PIRU", "PIST", "TSCA", "PIGL", "PIMA", "LALA", "Conifere"}
DEAD = {"Mort"}
SPECIES = {z: gpd.read_file(os.path.join(ROOT, "raw", f"Z{z}_polygons.gpkg"), ignore_geometry=True)["Label"].astype(str).values
           for z in (1, 2, 3)}

def group(lab):
    return "dead" if lab in DEAD else "conifer" if lab in CONIFER else "deciduous"

def dil(x, t):
    return cv2.dilate(x.astype(np.uint8), KERN[t]).astype(bool)

def run_decoder(dec, embed, hr0, hr1, pts, labs, multi):
    sparse, dense = sam.sam_prompt_encoder(points=(pts, labs), boxes=None, masks=None)
    logits, iou, _, _ = dec(image_embeddings=embed[None].float(), image_pe=sam.sam_prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sparse,
                            dense_prompt_embeddings=dense, multimask_output=multi, repeat_image=pts.shape[0] > 1,
                            high_res_features=[hr0[None].float(), hr1[None].float()])
    if multi:
        logits = logits[torch.arange(logits.shape[0], device=logits.device), iou.argmax(1)][:, None]
    return logits

@torch.no_grad()
def predict(model, variant, f, f_other, pts, labs, multi):
    kind, date, dec, fus = MODELS[model]
    if kind == "single":
        g = f[date]
        with torch.autocast(**AMP, enabled=variant == "amp"):       # "amp" = same precision path as the fusion heads
            return run_decoder(dec, g["embed"].to(DEV).float(), g["hr0"].to(DEV), g["hr1"].to(DEV), pts, labs, multi)
    if kind == "late":
        lg = [run_decoder(d, f[k]["embed"].to(DEV).float(), f[k]["hr0"].to(DEV), f[k]["hr1"].to(DEV), pts, labs, False)
              for d, k in zip(dec, date)]
        return (lg[0] + lg[1]) / 2
    second = {"normal": f[date], "dup": f["sept02"], "other": f_other[date]}[variant]   # date = the head's second date
    with torch.autocast(**AMP):                                     # as in train_fusion.evaluate
        e1 = f["sept02"]["embed"].to(DEV).float()[None]; e2 = second["embed"].to(DEV).float()[None]
        hr1 = f["sept02"]["hr1"].to(DEV)
        if fus.kind == "taf_ms":
            hr1 = fus.fuse_hr(hr1.float()[None], second["hr1"].to(DEV).float()[None])[0]
        if fus.fine:
            h, _ = fus(f["sept02"]["hr0"].to(DEV).float()[None], second["hr0"].to(DEV).float()[None])
            return run_decoder(dec, e1[0], h[0], hr1, pts, labs, multi)
        emb, _ = fus(e1, e2)
        return run_decoder(dec, emb[0], f["sept02"]["hr0"].to(DEV), hr1, pts, labs, multi)

def crown_rows(pred, cid_map, c, labels):
    gt = cid_map == c
    ys, xs = np.nonzero(gt | pred)
    y0, y1, x0, x1 = max(ys.min() - 16, 0), min(ys.max() + 17, 1024), max(xs.min() - 16, 0), min(xs.max() + 17, 1024)
    g, p, ids = gt[y0:y1, x0:x1], pred[y0:y1, x0:x1], cid_map[y0:y1, x0:x1]
    bg, bp = _boundary(g), _boundary(p)
    dbg = {t: dil(bg, t) for t in TOLS}; dbp = {t: dil(bp, t) for t in TOLS}
    area = g.sum(); inter = (g & p).sum()
    crown = dict(cid=c, sp=labels[c - 1], iou=inter / max((g | p).sum(), 1), area_px=int(area))
    for t in TOLS:
        if bp.sum() == 0 or bg.sum() == 0: crown[f"bf{t}"] = 0.0; continue
        pr, rc = (bp & dbg[t]).sum() / bp.sum(), (bg & dbp[t]).sum() / bg.sum()
        crown[f"bf{t}"] = 0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)
    pairs = []
    near = dil(g, 2)
    for b in np.unique(ids[near & (ids > 0) & (ids != c)]):
        mb = ids == b
        S = bg & dil(mb, 2); n = int(S.sum())
        if n == 0: continue
        bp_near = bp & dil(S, 10); nn_ = bp_near.sum()
        row = dict(cid=c, nb=int(b), sp_a=labels[c - 1], sp_b=labels[b - 1], n_shared=n,
                   spill=100.0 * (p & mb).sum() / area)
        for t in TOLS:
            rc = (S & dbp[t]).sum() / n; pr = (bp_near & dbg[t]).sum() / nn_ if nn_ else 0.0
            row[f"f{t}"] = 0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)
            if t == 2: row["r2"], row["p2"] = rc, pr
        pairs.append(row)
    return crown, pairs

def interior_point(gt):
    d = cv2.distanceTransform(gt.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(d.argmax(), d.shape)
    return [x + 0.5, y + 0.5]

tiles = pd.read_csv(os.path.join(TILES, "tiles.csv"))
prompts = torch.load(os.path.join(FEAT, "eval_prompts.pt"), weights_only=False)
points = torch.load(os.path.join(FEAT, "eval_points.pt"), weights_only=False) if a.points else None
sha = hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16]
print(f"boundary_scoring.py sha256 {sha}   configs {len(CONFIGS)} x prompts {len(PTYPES)}", flush=True)

for split in a.splits.split(","):
    def path(mo, va, kind): return os.path.join(OUT, f"{split}__{mo}__{va}__{kind}.csv")
    if not a.max_tiles and all(os.path.exists(path(mo, va, "pairs")) for mo, va in CONFIGS):
        print(split, "already done"); continue
    rows = [t for t in tiles[tiles.split == split].itertuples() if (t.zone, t.tile) in prompts and len(prompts[(t.zone, t.tile)]["ids"])]
    if a.max_tiles: rows = rows[:a.max_tiles]
    DATES = sorted({"sept02"} | {d for mo, _ in CONFIGS for d in ((MODELS[mo][1],) if isinstance(MODELS[mo][1], str) else MODELS[mo][1])})
    loadf = lambda t: {d: torch.load(os.path.join(FEAT, f"z{t.zone}", f"{t.tile}_{d}.pt")) for d in DATES}
    crowns = {c: [] for c in CONFIGS}; pairs = {c: [] for c in CONFIGS}
    t0 = time.time()
    for i, t in enumerate(rows):
        o = rows[(i + 1) % len(rows)]                               # "other" tile: the next one in the split
        f = loadf(t); f_other = loadf(o)
        cid = np.load(os.path.join(TILES, f"z{t.zone}", t.tile + ".npz"))["crown_id"].astype(np.int32)
        p = prompts[(t.zone, t.tile)]; ids = p["ids"]; labels = SPECIES[t.zone]
        pt = None if a.points else np.array([interior_point(cid == c) for c in ids], np.float32)
        if a.points: assert list(points[(t.zone, t.tile)]["ids"]) == list(ids)
        for ptype in PTYPES:
            for s in range(0, len(ids), 64):
                if a.points or ptype.startswith("point"):
                    pts = torch.as_tensor((points[(t.zone, t.tile)][ptype] if a.points else pt)[s:s + 64], dtype=torch.float32, device=DEV).view(-1, 1, 2)
                    labs = torch.ones((pts.shape[0], 1), dtype=torch.int32, device=DEV)
                else:
                    pts = torch.as_tensor(p[ptype][s:s + 64], dtype=torch.float32, device=DEV).view(-1, 2, 2)
                    labs = torch.tensor([[2, 3]], dtype=torch.int32, device=DEV).expand(pts.shape[0], -1)
                for mo, va in CONFIGS:
                    if ptype == "point3" and mo == "late": continue
                    if va in ("dup", "other") and ptype == "tight": continue
                    masks = to_masks(predict(mo, va, f, f_other, pts, labs, ptype == "point3")).cpu().numpy()
                    for k, mk in enumerate(masks):
                        cr, pr = crown_rows(mk, cid, ids[s + k], labels)
                        base = dict(zone=t.zone, tile=t.tile, prompt=ptype)
                        crowns[(mo, va)].append({**base, **cr}); pairs[(mo, va)] += [{**base, **r} for r in pr]
        print(f"  {split} {i + 1}/{len(rows)} z{t.zone} {t.tile}: {len(ids)} crowns  [{(time.time() - t0) / 60:.1f} min]", flush=True)
    for c in CONFIGS:
        dc, dp = pd.DataFrame(crowns[c]), pd.DataFrame(pairs[c])
        dp["diff_species"] = dp.sp_a != dp.sp_b
        dp["groups"] = ["-".join(sorted((group(x), group(y)))) for x, y in zip(dp.sp_a, dp.sp_b)]
        if not a.max_tiles:
            dc.to_csv(path(*c, "crowns"), index=False); dp.to_csv(path(*c, "pairs"), index=False)
        j = dc[dc.prompt == "jitter"]; q = dp[dp.prompt == "jitter"]
        print(f"{split} {c[0]:13s}{c[1]:7s} jitter: IoU {j.iou.mean():.4f} edge {j.bf2.mean():.4f} | shared edge "
              f"diff {q[q.diff_species].f2.mean():.4f} same {q[~q.diff_species].f2.mean():.4f} | "
              f"spill diff {q[q.diff_species].spill.mean():.3f} same {q[~q.diff_species].spill.mean():.3f} | cases {len(q)}", flush=True)
    if not a.max_tiles:
        open(os.path.join(OUT, f"{split}__script_sha256.txt"), "w").write(f"{sha} {time.strftime('%Y-%m-%d %H:%M')}\n")
