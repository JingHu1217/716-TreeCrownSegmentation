# Step 5: SAM automatic mode with a point grid (--grid_step 32 = 1.6 m, 16 = 0.8 m), painting, and crown/pair scores on the test tiles.
# (Code for "Temporal Affinity: Adding a Temporal Dimension to the Segment Anything Model for Tree Crown Delineation"; commands in README.md, Set A)
"""Prompt-free crown outlining with SAM 2.1, with and without cues computed from the Sept 2 RGB photo only.

Runs (all fully automatic: no person draws a box or clicks)
  R0  grid clicks, plain SAM                          (standard SAM automatic mode)
  R0f grid clicks, fine-tuned point head (P_sept02_s0)
  R1  R0f + split/join with SHAPE + SIZE              (forest knowledge only)
  R2  R1  + GAPS                                      (dark gaps / edges between crowns)
  R3  R2  + TREETOPS                                  (all cues)
  R4  treetop clicks, fine-tuned point head           (cue chooses where to click)
  R5  R4  + split/join with all cues
  R1-R7 are earlier ideas, tried on the validation tiles only and not used in the paper (see README.md, Set A).
Cues (computed on the Sept 2 photo at 10 cm; size prior from TRAINING crowns only)
  brightness L = 0.299 R + 0.587 G + 0.114 B
  treetops   : local brightness peaks of blurred L, window radius r, prominence >= p (in tile std), not in a gap
  gaps       : G = 0.6 * darkness (below the tile's pct-th percentile) + 0.4 * edge strength, in 0..1
  shape      : distance-to-edge peaks inside a blob (likely crown centres)
  size       : training crown areas: A_min (10th pct), A_med (median), A_90 (90th pct)
Scoring (only around labelled crowns; not every tree is labelled)
  counted outlines: >= 50% on labelled crowns and not touching the tile edge; labelled crowns: not touching the edge
  match by best overlap (Hungarian), found if IoU >= 0.5 -> precision, recall, F1 (main), mean IoU,
  merge rate (crown shares one outline with another labelled crown), split rate (crown broken into 2+ outlines)
Settings are tuned on the VALIDATION tiles (best F1), then each run is scored ONCE on the test tiles.
Usage: python pipeline/step5_run_automatic_mode.py --pilot --runs R0f --split test --grid_step 32 --label _test
       [--root ROOT] [--head ROOT/results/P_sept02_s0/best.pt]   (every run used in the paper: README.md, Set A)
The paper uses R0 (plain decoder) and R0f (fine-tuned decoder) with --pilot, i.e. fixed settings, scored once on test.
"""
import os, sys, copy, time, json, argparse, itertools
import numpy as np, pandas as pd, torch, torch.nn.functional as F, cv2
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.cluster.vq import kmeans2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sam_helpers import load_sam

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.environ.get("TREECROWN_ROOT", r"D:\QuebecTrees"))
ap.add_argument("--head", default=None, help="fine-tuned point head (default: <root>/results/P_sept02_s0/best.pt)")
ap.add_argument("--runs", default="R0,R0f,R1,R2,R3,R4,R5")
ap.add_argument("--max_tiles", type=int, default=0, help="for quick tests only")
ap.add_argument("--pilot", action="store_true", help="quick check: validation tiles only, fixed settings, no tuning, no test")
ap.add_argument("--split", default="val", choices=["val", "test"], help="quick check (--pilot) on validation or test tiles (fixed settings)")
ap.add_argument("--grid_step", type=int, default=32, help="click spacing in 5 cm pixels: 32 = 1.6 m (default), 16 = 0.8 m")
ap.add_argument("--label", default="", help="added to run names and output files, e.g. _taf (so results don't overwrite)")
a = ap.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
TILES, FEAT = os.path.join(a.root, "tiles"), os.path.join(a.root, "features")
OUT = os.path.join(a.root, "results", "auto_cues"); os.makedirs(os.path.join(OUT, "test_outlines"), exist_ok=True)
HEAD = a.head or os.path.join(a.root, "results", "P_sept02_s0", "best.pt")
RUNS = a.runs.split(",")
S, PX = 512, 0.1                      # work at 512 x 512 = 10 cm pixels
_logf = open(os.path.join(OUT, "run_log.txt"), "a", encoding="utf-8")
def log(*s):
    print(*s, flush=True); print(*s, file=_logf, flush=True)
t0 = time.time()

# ------------------------------------------------------------------ models
class Fusion(torch.nn.Module):
    """Same 0.8 m fusion blocks as tool/train_fusion_points.py (needed to load a two-date head)."""
    def __init__(self, kind, C=256):
        super().__init__(); self.kind = kind; nn = torch.nn
        if kind in ("concat", "diff"):
            self.mix = nn.Conv2d(2 * C, C, 1)
        elif kind == "attn":
            self.score = nn.Sequential(nn.Conv2d(2 * C, 64, 1), nn.GELU(), nn.Conv2d(64, 2, 1))
            self.gate = nn.Parameter(torch.zeros(1))
        elif kind == "taf":
            self.offsets = [(dy, dx) for dil in (1, 2) for dy in (-dil, 0, dil) for dx in (-dil, 0, dil) if (dy, dx) != (0, 0)]
            self.proj = nn.Sequential(nn.Conv2d(C, 64, 1), nn.GroupNorm(8, 64), nn.GELU(), nn.Conv2d(64, 64, 1))
            self.mix = nn.Conv2d(2 * C + len(self.offsets), C, 1)

    def affinity(self, e1, e2):
        d = F.normalize(self.proj(e2 - e1), dim=1)
        dp = F.pad(d, (2, 2, 2, 2), mode="replicate"); H, W = d.shape[-2:]
        return torch.cat([(d * dp[:, :, 2 + dy:2 + dy + H, 2 + dx:2 + dx + W]).sum(1, keepdim=True)
                          for dy, dx in self.offsets], 1)

    def forward(self, e1, e2):
        k = self.kind
        if k == "avg": return (e1 + e2) / 2, None
        if k == "concat": return e1 + self.mix(torch.cat([e1, e2], 1)), None
        if k == "diff": return e1 + self.mix(torch.cat([e1, (e2 - e1).abs()], 1)), None
        if k == "attn":
            w = torch.softmax(self.score(torch.cat([e1, e2], 1)), 1)
            return e1 + self.gate * (w[:, :1] * e1 + w[:, 1:] * e2 - e1), None
        A = self.affinity(e1, e2)
        return e1 + self.mix(torch.cat([e1, e2, A], 1)), A


sam = load_sam("sam2.1_b.pt", DEV)
decoders = {"plain": sam.sam_mask_decoder}
PLAIN_RUNS = ("R0", "R3p", "R4p", "R5p")                              # runs that use plain SAM (no trained model needed)
if any(r not in PLAIN_RUNS for r in RUNS):
    if not os.path.exists(HEAD):
        sys.exit(f"Fine-tuned point head not found: {HEAD}\nRun the Sept 2-only point model first (EXP4_REFERENCE.bat).")
    _ck = torch.load(HEAD, map_location=DEV, weights_only=False)
    dec = copy.deepcopy(sam.sam_mask_decoder); dec.load_state_dict(_ck["decoder"])
    decoders["tuned"] = dec.to(DEV).eval()
    FUSE = _ck.get("args", {}).get("fusion", "none")                   # two-date head (e.g. TAF on the 0.8 m grid)?
    if FUSE != "none":
        if FUSE not in ("avg", "concat", "diff", "attn", "taf"):
            sys.exit(f"automatic mode supports 0.8 m fusion heads only (avg, concat, diff, attn, taf), not '{FUSE}'")
        SECOND = _ck["args"].get("second", "sept28")
        fusion_net = Fusion(FUSE).to(DEV).eval(); fusion_net.load_state_dict(_ck["fusion"])
    log(f"tuned head: {HEAD} (fusion={FUSE}, trained with clicks={_ck.get('args', {}).get('clicks', 'inner')})")
else:
    FUSE = "none"


@torch.no_grad()
def tuned_embed(feat, tile_row):
    """0.8 m grid for the tuned head: Sept 2 alone, or Sept 2 fused with the second date (same as in training)."""
    if FUSE == "none": return feat["embed"]
    f2 = torch.load(os.path.join(FEAT, f"z{tile_row.zone}", f"{tile_row.tile}_{SECOND}.pt"))
    return fusion_net(feat["embed"].to(DEV).float()[None], f2["embed"].to(DEV).float()[None])[0][0]


@torch.no_grad()
def decode_points(feat, pts, head, min_area):
    """pts: (N,2) xy in 1024 px. Returns candidate masks (bool, 512x512) and scores (predicted IoU).
    Plain SAM keeps all 3 multimask outputs per click (as SAM's automatic mode does); the tuned head gives 1."""
    dec = decoders[head]; multi = head == "plain"
    embed, hr0, hr1 = (feat[k].to(DEV).float() for k in ("embed", "hr0", "hr1"))
    if head == "tuned" and "embed_tuned" in feat: embed = feat["embed_tuned"].to(DEV).float()
    masks, scores, stabs = [], [], []
    for s in range(0, len(pts), 64):
        p = torch.as_tensor(pts[s:s + 64], dtype=torch.float32, device=DEV).view(-1, 1, 2)
        lab = torch.ones((p.shape[0], 1), dtype=torch.int32, device=DEV)
        sparse, dense = sam.sam_prompt_encoder(points=(p, lab), boxes=None, masks=None)
        lg, iou, _, _ = dec(image_embeddings=embed[None], image_pe=sam.sam_prompt_encoder.get_dense_pe(),
                            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=multi,
                            repeat_image=p.shape[0] > 1, high_res_features=[hr0[None], hr1[None]])
        lg = F.interpolate(lg.float(), size=(S, S), mode="bilinear", align_corners=False).flatten(0, 1)
        iou = iou.float().flatten()
        stab = (lg > 1).sum((1, 2)).float() / (lg > -1).sum((1, 2)).clamp(min=1).float()   # SAM's stability score
        m = lg > 0; keep = (stab >= min(GRID["stab"])) & (m.sum((1, 2)) >= min_area) & (iou >= min(GRID["tau"]))
        masks.append(np.packbits(m[keep].cpu().numpy(), axis=-1)); scores.append(iou[keep].cpu().numpy())
        stabs.append(stab[keep].cpu().numpy())
    if not masks: return EMPTY
    return np.concatenate(masks), np.concatenate(scores), np.concatenate(stabs)


EMPTY = (np.zeros((0, S, S // 8), np.uint8), np.zeros(0), np.zeros(0))


def paint(masks, scores, stabs, tau, stab, min_area):
    """Keep confident outlines, best first; each pixel goes to one outline (also removes duplicates)."""
    lab = np.zeros((S, S), np.int32); n = 0
    for i in np.argsort(-scores):
        if scores[i] < tau: break
        if stabs[i] < stab: continue
        mi = np.unpackbits(masks[i], axis=-1).astype(bool)
        new = mi & (lab == 0); a_ = new.sum()
        if a_ >= min_area and a_ >= 0.5 * mi.sum():
            n += 1; lab[new] = n
    return lab


# ------------------------------------------------------------------ cues
def rgb_small(tile):
    return cv2.resize(tile["sept02"], (S, S), interpolation=cv2.INTER_AREA).astype(np.float32)


def luminance(rgb):
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def gap_map(L, pct):
    Lb = ndi.gaussian_filter(L, 1.5)
    thr, lo = np.percentile(Lb, pct), np.percentile(Lb, 1)
    dark = np.clip((thr - Lb) / max(thr - lo, 1e-6), 0, 1)
    gm = np.hypot(ndi.sobel(ndi.gaussian_filter(L, 1.0), 0), ndi.sobel(ndi.gaussian_filter(L, 1.0), 1))
    edge = np.clip(gm / max(np.percentile(gm, 99), 1e-6), 0, 1)
    return np.clip(0.6 * dark + 0.4 * edge, 0, 1)


def treetops(L, G, r_m, p):
    """Local brightness peaks. Returns (N,2) xy in 512-px space."""
    r = max(int(round(r_m / PX)), 2)
    Ls = ndi.gaussian_filter(L, r / 2.0); Ls = (Ls - Ls.mean()) / (Ls.std() + 1e-6)
    w = 2 * r + 1
    peak = (Ls == ndi.maximum_filter(Ls, size=w)) & (Ls - ndi.minimum_filter(Ls, size=w) >= p) & (G < 0.5)
    ys, xs = np.nonzero(peak)
    return np.stack([xs, ys], 1).astype(np.float32)


def size_prior(tiles):
    """Crown areas (10 cm px) of whole training crowns."""
    areas = []
    for t in tiles[tiles.split == "train"].itertuples():
        cid = np.load(os.path.join(TILES, f"z{t.zone}", t.tile + ".npz"))["crown_id"]
        border = np.unique(np.concatenate([cid[0], cid[-1], cid[:, 0], cid[:, -1]]))
        cnt = np.bincount(cid.ravel().astype(np.int64))
        ids = np.setdiff1d(np.nonzero(cnt)[0], np.r_[0, border])
        areas.append(cnt[ids] / 4.0)                                  # 5 cm px -> 10 cm px
    A = np.concatenate(areas)
    return dict(A_min=float(np.percentile(A, 10)), A_med=float(np.median(A)), A_90=float(np.percentile(A, 90)),
                r_med=float(np.sqrt(np.median(A) / np.pi)), n=int(len(A)))


# ------------------------------------------------------------------ split / join
def suspicious(m, area, A):
    """Looks like 2+ crowns: much bigger than a usual crown, or bigger than average AND pinched (low solidity)."""
    if area > A["A_90"]: return True
    if area < A["A_med"]: return False
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.contourArea(cv2.convexHull(max(cs, key=cv2.contourArea))) if cs else area
    return area / max(hull, 1) < 0.8


def refine(lab, G, tops, prm, use):
    """use: dict(shape, size, gaps, tops). Splits blobs that look like several crowns, then joins pieces that are not crowns."""
    r = max(int(round(prm["r"] / PX)), 2); A = PRIOR
    out = np.zeros_like(lab); n = 0
    top_img = np.zeros((S, S), bool)
    if use["tops"] and len(tops):
        top_img[tops[:, 1].astype(int).clip(0, S - 1), tops[:, 0].astype(int).clip(0, S - 1)] = True
    for sl, idx in zip(ndi.find_objects(lab), range(1, lab.max() + 1)):
        if sl is None: continue
        sl = tuple(slice(max(s.start - 2, 0), min(s.stop + 2, S)) for s in sl)
        m = lab[sl] == idx; area = m.sum()
        if use.get("selective") and not suspicious(m, area, A):       # only touch outlines that look like 2+ crowns
            n += 1; out[sl][m] = n; continue
        dt = ndi.distance_transform_edt(m)
        markers = []
        if use["shape"]:                                              # distance-to-edge peaks = crown centres
            pk = (dt == ndi.maximum_filter(dt, size=2 * r + 1)) & (dt >= 0.35 * A["r_med"]) & m
            markers += [tuple(x) for x in np.argwhere(pk)]
        if use["tops"]:
            markers += [tuple(x) for x in np.argwhere(top_img[sl] & m)]
        keep = []                                                     # one marker per crown: drop markers closer than r
        for mk in sorted(markers, key=lambda q: -dt[q]):
            if all((mk[0] - k[0]) ** 2 + (mk[1] - k[1]) ** 2 >= r * r for k in keep): keep.append(mk)
        k_size = int(round(area / A["A_med"])) if use["size"] and area > A["A_90"] and not use.get("selective") else 0
        if k_size > len(keep):                                        # too big for the crowns found: use k-means centres
            pts = np.argwhere(m).astype(float)
            pts = pts[np.random.default_rng(0).permutation(len(pts))[:1500]]          # enough points to place centres
            try: cen, _ = kmeans2(pts, k_size, iter=10, minit="++", seed=0)
            except TypeError: cen, _ = kmeans2(pts, k_size, iter=10, minit="++", rng=0)
            keep = [tuple(np.clip(np.round(c).astype(int), 0, np.array(m.shape) - 1)) for c in cen]
        if len(keep) >= 2:
            surf = 1 - dt / max(dt.max(), 1)                          # low at crown centres, high at edges / waists
            if use["gaps"]: surf = surf + G[sl]
            cost = (255 * surf / max(surf.max(), 1e-6)).astype(np.uint8)
            mk = np.zeros(m.shape, np.int16); mk[~m] = len(keep) + 1
            for j, q in enumerate(keep, 1):
                if m[q]: mk[q] = j
            ws = ndi.watershed_ift(cost, mk)
            pieces = [(ws == j) & m for j in range(1, len(keep) + 1)]
            if use.get("selective") and min(pc.sum() for pc in pieces) < A["A_min"]:
                pieces = [m]                                          # a piece would be smaller than a real crown: don't split
        else:
            pieces = [m]
        for pc in pieces:
            if pc.sum() == 0: continue
            n += 1; out[sl][pc] = n
    # join: pieces that are too small, or have no treetop, go to the neighbour with the longest shared border
    if (use["size"] or use["tops"]) and not use.get("selective"):
        tops_in = ndi.sum(top_img, out, index=np.arange(1, n + 1)) if use["tops"] else np.ones(n)
        areas = ndi.sum(np.ones_like(out), out, index=np.arange(1, n + 1))
        for i in np.argsort(areas):
            idx = i + 1; sl = ndi.find_objects((out == idx).astype(np.int8))
            if not sl or sl[0] is None: continue
            sl = tuple(slice(max(q.start - 1, 0), min(q.stop + 1, S)) for q in sl[0])
            sub = out[sl]; seg = sub == idx
            small = use["size"] and areas[i] < A["A_min"]
            notop = use["tops"] and tops_in[i] == 0 and areas[i] < A["A_med"]
            if not (small or notop): continue
            ring = ndi.binary_dilation(seg) & ~seg & (sub > 0)
            if not ring.any(): continue
            nb, cnt = np.unique(sub[ring], return_counts=True); j = nb[np.argmax(cnt)]
            if use["gaps"] and G[sl][ring & (sub == j)].mean() > prm.get("g_join", 0.5): continue   # real gap: keep apart
            sub[seg] = j
    return out


# ------------------------------------------------------------------ scoring
def pair_scores(pred, cid512, zone):
    """Touching labelled crowns (both not on the tile edge). Each crown's 'own' outline = the outline covering most of it,
    if it covers >= 50% of the crown. A pair is SEPARATED if both crowns have their own outline and they differ,
    MERGED if both crowns' own outline is the same one. Split by different / same species."""
    border = set(np.unique(np.concatenate([cid512[0], cid512[-1], cid512[:, 0], cid512[:, -1]])).tolist())
    ids = set(np.unique(cid512).tolist()) - border - {0}
    P = PAIRS.get(zone)
    out = {f"{k}_{t}": 0 for k in ("pairs", "sep", "mrg") for t in ("diff", "same")}
    if P is None or not ids: return out
    P = P[P.cid_a.isin(ids) & P.cid_b.isin(ids)]
    if not len(P): return out
    gcnt = np.bincount(cid512.ravel(), minlength=cid512.max() + 1)
    m = (cid512 > 0) & (pred > 0)
    key, inter = np.unique(cid512[m] * 100000 + pred[m], return_counts=True)
    own = {}
    for k, it in zip(key, inter):
        g, p = k // 100000, k % 100000
        if g in ids and it >= 0.5 * gcnt[g]: own[g] = p
    for ca, cb, pt in zip(P.cid_a, P.cid_b, P.pair_type):
        t = "diff" if pt == "mixed" else "same" if pt == "same" else None
        if t is None: continue
        out[f"pairs_{t}"] += 1
        if ca in own and cb in own:
            if own[ca] != own[cb]: out[f"sep_{t}"] += 1
            else: out[f"mrg_{t}"] += 1
    return out


def score_tile(pred, cid512):
    border = np.unique(np.concatenate([cid512[0], cid512[-1], cid512[:, 0], cid512[:, -1]]))
    pborder = np.unique(np.concatenate([pred[0], pred[-1], pred[:, 0], pred[:, -1]]))
    gcnt = np.bincount(cid512.ravel(), minlength=cid512.max() + 1)
    gt = np.setdiff1d(np.nonzero(gcnt)[0], np.r_[0, border])
    pcnt = np.bincount(pred.ravel(), minlength=pred.max() + 1)
    on_lab = np.bincount(pred[cid512 > 0].ravel(), minlength=pred.max() + 1)
    pr = np.array([p for p in np.nonzero(pcnt)[0] if p > 0 and p not in pborder and on_lab[p] >= 0.5 * pcnt[p]], int)
    both = (cid512 > 0) & (pred > 0)
    key, inter = np.unique(cid512[both].astype(np.int64) * 100000 + pred[both], return_counts=True)
    gi, pi = key // 100000, key % 100000
    res = dict(gt=len(gt), pred=len(pr), tp=0, iou_sum=0.0, merged=0, split=0)
    if len(gt) == 0: return res
    gpos = {g: i for i, g in enumerate(gt)}; ppos = {p: j for j, p in enumerate(pr)}
    M = np.zeros((len(gt), max(len(pr), 1)))
    cover_g = {}                                                      # crown -> [fraction covered by each outline]
    for g, p, it in zip(gi, pi, inter):
        if g in gpos:
            cover_g.setdefault(g, []).append(it / gcnt[g])
            if p in ppos: M[gpos[g], ppos[p]] = it / (gcnt[g] + pcnt[p] - it)
    if len(pr):
        r_, c_ = linear_sum_assignment(-M); ok = M[r_, c_] >= 0.5
        res["tp"] = int(ok.sum()); res["iou_sum"] = float(M[r_, c_][ok].sum())
    # merge: an outline covers >= 50% of this crown AND >= 50% of another labelled crown
    big = {}                                                          # outline -> crowns it covers >= 50%
    for g, p, it in zip(gi, pi, inter):
        if it >= 0.5 * gcnt[g]: big.setdefault(p, set()).add(g)
    res["merged"] = sum(1 for g in gt if any(g in s and len(s) >= 2 for s in big.values()))
    res["split"] = sum(1 for g in gt if sum(f >= 0.25 for f in cover_g.get(g, [])) >= 2)
    return res


def summarise(rows):
    d = pd.DataFrame(rows); tp, gt, pr = d["tp"].sum(), d["gt"].sum(), d["pred"].sum()
    pairs = {}
    if "pairs_diff" in d:
        for t in ("diff", "same"):
            n = max(d[f"pairs_{t}"].sum(), 1)
            pairs[f"separated_{t}"] = d[f"sep_{t}"].sum() / n; pairs[f"merged_{t}"] = d[f"mrg_{t}"].sum() / n
        n = max(d.pairs_diff.sum() + d.pairs_same.sum(), 1)
        pairs = dict(separated=(d.sep_diff.sum() + d.sep_same.sum()) / n, merged_pairs=(d.mrg_diff.sum() + d.mrg_same.sum()) / n,
                     **pairs, touching_pairs=int(n))
    P, R = tp / max(pr, 1), tp / max(gt, 1)
    return dict(F1=2 * P * R / max(P + R, 1e-9), precision=P, recall=R, mean_iou=d["iou_sum"].sum() / max(tp, 1),
                merge_rate=d["merged"].sum() / max(gt, 1), split_rate=d["split"].sum() / max(gt, 1), crowns=int(gt), outlines=int(pr),
                **pairs)


# ------------------------------------------------------------------ the runs
CFG = {   # head, clicks, cues used in split/join
    "R0":  ("plain", "grid", None),
    "R0f": ("tuned", "grid", None),
    "R1":  ("tuned", "grid", dict(shape=1, size=1, gaps=0, tops=0)),
    "R2":  ("tuned", "grid", dict(shape=1, size=1, gaps=1, tops=0)),
    "R3":  ("tuned", "grid", dict(shape=1, size=1, gaps=1, tops=1)),
    "R4":  ("tuned", "tops", None),
    "R5":  ("tuned", "tops", dict(shape=1, size=1, gaps=1, tops=1)),
    "R6":  ("tuned", "grid", dict(shape=1, size=1, gaps=1, tops=1, selective=1)),   # cues only on suspicious outlines, no joining
    "R7":  ("tuned", "grid", dict(shape=1, size=1, gaps=0, tops=0, selective=1)),   # same, shape + size only
    "R3p": ("plain", "grid", dict(shape=1, size=1, gaps=1, tops=1)),   # plain-SAM versions (quick check without a trained model)
    "R4p": ("plain", "tops", None),
    "R5p": ("plain", "tops", dict(shape=1, size=1, gaps=1, tops=1)),
}
GRID = dict(tau=[0.3, 0.5, 0.7, 0.88], stab=[0.7, 0.8, 0.9], r=[0.8, 1.2, 1.6], pct=[10, 20], p=[0.5, 1.0])
GRID_PTS = np.stack(np.meshgrid(np.arange(16, 1024, a.grid_step), np.arange(16, 1024, a.grid_step)), -1).reshape(-1, 2).astype(np.float32)


BEST_TAU = {}


def settings(run):
    head, clicks, use = CFG[run]
    base = {"R1": "R0f", "R2": "R0f", "R3": "R0f", "R6": "R0f", "R7": "R0f", "R5": "R4", "R3p": "R0", "R5p": "R4p"}.get(run)
    grid = dict(GRID, tau=[BEST_TAU[base][0]], stab=[BEST_TAU[base][1]]) if base in BEST_TAU else GRID
    keys = ["tau", "stab"] + (["r", "p"] if clicks == "tops" or (use and use["tops"]) else (["r"] if use else []))
    if use and use["gaps"] or clicks == "tops": keys.append("pct")
    keys = list(dict.fromkeys(keys))
    return [dict(zip(keys, v)) for v in itertools.product(*[grid[k] for k in keys])]


def run_tiles(rows_t, run, combos, save=False):
    head, clicks, use = CFG[run]; acc = {i: [] for i in range(len(combos))}
    min_area = 0.25 * PRIOR["A_min"]
    for t in rows_t.itertuples():
        tile = np.load(os.path.join(TILES, f"z{t.zone}", t.tile + ".npz"))
        cid512 = tile["crown_id"][1::2, 1::2].astype(np.int64)
        if not (cid512 > 0).any(): continue
        feat = torch.load(os.path.join(FEAT, f"z{t.zone}", f"{t.tile}_sept02.pt"))
        if head == "tuned" and FUSE != "none": feat["embed_tuned"] = tuned_embed(feat, t)   # two-date head
        L = luminance(rgb_small(tile)); cache = {}
        for i, c in enumerate(combos):
            G = gap_map(L, c.get("pct", 15))
            tops = treetops(L, G, c["r"], c["p"]) if "p" in c else np.zeros((0, 2), np.float32)
            ck = (clicks, c.get("r"), c.get("p"), c.get("pct")) if clicks == "tops" else ("grid",)
            if ck not in cache:
                pts = tops * 2 + 1 if clicks == "tops" else GRID_PTS
                cache[ck] = decode_points(feat, pts, head, min_area) if len(pts) else EMPTY
            lab = paint(*cache[ck], c["tau"], c["stab"], min_area)
            if use: lab = refine(lab, G, tops, c, use)
            r_ = score_tile(lab, cid512); r_.update(pair_scores(lab, cid512, t.zone)); r_["tile"] = t.tile; acc[i].append(r_)
            if save:
                d_ = os.path.join(OUT, "pilot_outlines" if a.pilot else "test_outlines"); os.makedirs(d_, exist_ok=True)
                np.savez_compressed(os.path.join(d_, f"{run}{a.label}_z{t.zone}_{t.tile}.npz"), outlines=lab.astype(np.uint16))
    return acc


tiles = pd.read_csv(os.path.join(TILES, "tiles.csv"))
_tp = pd.read_csv(os.path.join(TILES, "touching_pairs.csv"))
PAIRS = {z: g for z, g in _tp.groupby("zone")}
val, test = tiles[tiles.split == "val"], tiles[tiles.split == "test"]
if a.max_tiles: val, test = val.head(a.max_tiles), test.head(a.max_tiles)
pf = os.path.join(OUT, "size_prior.json")
PRIOR = json.load(open(pf)) if os.path.exists(pf) else size_prior(tiles)
json.dump(PRIOR, open(pf, "w"), indent=1)
log(f"size prior from {PRIOR['n']} training crowns (10 cm px): A_min {PRIOR['A_min']:.0f}, A_med {PRIOR['A_med']:.0f}, "
    f"A_90 {PRIOR['A_90']:.0f} ({PRIOR['A_med'] * PX * PX:.1f} m2 median)")

PILOT = dict(tau=0.7, stab=0.9, r=1.2, p=0.5, pct=15)              # fixed settings for the quick check (plain SAM: SAM's defaults)
PILOT_TUNED = dict(PILOT, tau=0.5, stab=0.7)                         # fine-tuned model: its outlines are less "sharp", so looser filters
if a.pilot:
    rows = []
    for run in RUNS:
        t1 = time.time(); keys = settings(run)[0].keys(); c = {k: (PILOT if CFG[run][0] == "plain" else PILOT_TUNED)[k] for k in keys}
        res = run_tiles(val if a.split == "val" else test, run, [c], save=True)[0]
        pd.DataFrame(res).to_csv(os.path.join(OUT, f"pilot_per_tile_{run}{a.label}.csv"), index=False)
        rows.append(dict(run=run + a.label, **summarise(res), settings=json.dumps(c)))
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f"pilot_summary{a.label}.csv"), index=False)
        q = rows[-1]
        log(f"PILOT {run}{a.label}: touching pairs separated {q['separated']:.3f} (different species {q['separated_diff']:.3f}, "
            f"same {q['separated_same']:.3f}), merged {q['merged_pairs']:.3f} | F1 {q['F1']:.3f}, split {q['split_rate']:.3f} | "
            f"{(time.time() - t1) / 60:.1f} min")
    log("\n" + pd.DataFrame(rows).drop(columns=["settings"]).round(3).to_string(index=False))
    log(f"\nPilot done in {(time.time() - t0) / 60:.1f} min -> {os.path.join(OUT, f'pilot_summary{a.label}.csv')}"); sys.exit()

summary = []
for run in RUNS:
    t1 = time.time(); combos = settings(run)
    acc = run_tiles(val, run, combos)
    tune = pd.DataFrame([dict(run=run + a.label, **c, **summarise(acc[i])) for i, c in enumerate(combos)])
    tune.to_csv(os.path.join(OUT, f"val_tuning_{run}{a.label}.csv"), index=False)
    best = combos[int(tune.F1.values.argmax())]; BEST_TAU[run] = (best["tau"], best["stab"])
    te = run_tiles(test, run, [best], save=True)[0]
    pd.DataFrame(te).to_csv(os.path.join(OUT, f"test_per_tile_{run}{a.label}.csv"), index=False)
    s = dict(run=run + a.label, **summarise(te), settings=json.dumps(best), val_F1=float(tune.F1.max()))
    summary.append(s); pd.DataFrame(summary).to_csv(os.path.join(OUT, f"test_summary{a.label}.csv"), index=False)
    log(f"{run}: test F1 {s['F1']:.3f} (P {s['precision']:.3f}, R {s['recall']:.3f}), mean IoU {s['mean_iou']:.3f}, "
        f"merge {s['merge_rate']:.3f}, split {s['split_rate']:.3f} | settings {best} | {(time.time() - t1) / 60:.1f} min")

pd.set_option("display.width", 200)
log("\n" + pd.DataFrame(summary).drop(columns=["settings"]).round(3).to_string(index=False))
log(f"\nDone in {(time.time() - t0) / 60:.1f} min -> {OUT}")
