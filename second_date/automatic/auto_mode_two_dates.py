"""Automatic mode (grid clicks, no person prompts) with one- and two-date point heads. 2026-12-01.

Same procedure as Jing's tool/auto_cues.py run R0f in --pilot mode (fixed settings for fine-tuned heads: tau 0.5, stability 0.7;
min area 0.25 * A_min; clicks on an even grid), but the head can be a fusion head (Sept 2 + second date).
Jing's functions paint / score_tile / pair_scores / summarise / size_prior are taken unchanged from her file (origin/main
tool/auto_cues.py, now pipeline/step5_run_automatic_mode.py); the Fusion block is taken unchanged from
second_date/train_fusion_points.py. Only the decoding step is new: it fuses the two dates' embeddings first.

Grids: 32 px (1.6 m, Jing's default) and 16 px (0.8 m, "dense").
Variants: normal; dup = second date replaced by a Sept 2 copy (copy test); other = another tile's second date.
Output: results\\auto_dates\\<split>__<run>__<variant>__g<step>.csv (per tile; finished files are skipped -> resumable)
Usage (from the data folder TREECROWN_ROOT, where sam2.1_b.pt is): python second_date\\automatic\\auto_mode_two_dates.py REPO --runs P_sept02_s0,P_taf_s0 [--split val] [--grids 32,16] [--variants normal,dup]
"""
import os, sys, ast, json, time, copy, argparse
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, cv2
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("--runs", required=True); ap.add_argument("--split", default="val")
ap.add_argument("--grids", default="32,16"); ap.add_argument("--variants", default="normal,dup")
ap.add_argument("--tau", type=float, default=0.5); ap.add_argument("--stab", type=float, default=0.7)
ap.add_argument("--out", default=os.path.join(os.environ.get("TREECROWN_ROOT", r"D:\QuebecTrees"), "results", "auto_dates"))
a = ap.parse_args()
ROOT = os.environ.get("TREECROWN_ROOT", r"D:\QuebecTrees"); DEV = "cuda"
TILES, FEAT = os.path.join(ROOT, "tiles"), os.path.join(ROOT, "features")
OUT = a.out; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(a.repo, "second_date"))
from samcore import load_sam

def take(path, names):
    """Source of the named top-level functions / classes of a file, unchanged."""
    src = open(path, encoding="utf-8").read(); tree = ast.parse(src)
    return "\n\n".join(ast.get_source_segment(src, n) for n in tree.body if getattr(n, "name", None) in names)

S, PX = 512, 0.1
EMPTY = (np.zeros((0, S, S // 8), np.uint8), np.zeros(0), np.zeros(0))
exec(take(os.path.join(a.repo, "pipeline", "step5_run_automatic_mode.py"), {"paint", "score_tile", "pair_scores", "summarise", "size_prior"}))
exec(take(os.path.join(a.repo, "second_date", "train_fusion_points.py"), {"Fusion"}))

tiles = pd.read_csv(os.path.join(TILES, "tiles.csv"))
PAIRS_FILE = os.path.join(TILES, "touching_pairs.csv")     # Jing's list (the paper's numbers come from rescore_auto.py with it)
_tp = pd.read_csv(PAIRS_FILE); PAIRS = {z: g for z, g in _tp.groupby("zone")}
pf = os.path.join(OUT, "size_prior.json")
PRIOR = json.load(open(pf)) if os.path.exists(pf) else size_prior(tiles); json.dump(PRIOR, open(pf, "w"), indent=1)
print(f"size prior: A_min {PRIOR['A_min']:.0f}, A_med {PRIOR['A_med']:.0f}, A_90 {PRIOR['A_90']:.0f} (Jing's log: 222 / 798 / 2459)")
MIN_AREA = 0.25 * PRIOR["A_min"]
rows_t = tiles[tiles.split == a.split]
sam = load_sam("sam2.1_b.pt", DEV)

@torch.no_grad()
def decode_points(members, pts):
    """As Jing's decode_points for a tuned head (one mask per click), with the fusion block applied first.
    members: list of (dec, fusion, args, f, f2). Two members = late fusion: mask logits and predicted IoU averaged per click,
    stability computed on the averaged logits (added 2026-12-02)."""
    embs = []
    for dec, fusion, args, f, f2 in members:
        e1 = f["embed"].to(DEV).float()[None]; hr0 = f["hr0"].to(DEV).float(); hr1 = f["hr1"].to(DEV).float()
        if args["fusion"] != "none":
            e2 = f2["embed"].to(DEV).float()[None]
            if args["fusion"] == "taf_ms": hr1 = fusion.fuse_hr(hr1[None], f2["hr1"].to(DEV).float()[None])[0]
            e1, _ = fusion(e1, e2)
        embs.append((dec, e1[0], hr0, hr1))
    masks, scores, stabs = [], [], []
    for s in range(0, len(pts), 64):
        p = torch.as_tensor(pts[s:s + 64], dtype=torch.float32, device=DEV).view(-1, 1, 2)
        lab = torch.ones((p.shape[0], 1), dtype=torch.int32, device=DEV)
        sparse, dense = sam.sam_prompt_encoder(points=(p, lab), boxes=None, masks=None)
        lgs, ious = [], []
        for dec, embed, hr0, hr1 in embs:
            lg, iou, _, _ = dec(image_embeddings=embed[None], image_pe=sam.sam_prompt_encoder.get_dense_pe(),
                                sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=False,
                                repeat_image=p.shape[0] > 1, high_res_features=[hr0[None], hr1[None]])
            lgs.append(lg.float()); ious.append(iou.float())
        lg, iou = sum(lgs) / len(lgs), sum(ious) / len(ious)
        lg = F.interpolate(lg, size=(S, S), mode="bilinear", align_corners=False).flatten(0, 1); iou = iou.flatten()
        stab = (lg > 1).sum((1, 2)).float() / (lg > -1).sum((1, 2)).clamp(min=1).float()
        m = lg > 0; keep = (stab >= a.stab) & (m.sum((1, 2)) >= MIN_AREA) & (iou >= a.tau)
        masks.append(np.packbits(m[keep].cpu().numpy(), axis=-1)); scores.append(iou[keep].cpu().numpy()); stabs.append(stab[keep].cpu().numpy())
    return np.concatenate(masks), np.concatenate(scores), np.concatenate(stabs)

def load_head(run):
    ck = torch.load(os.path.join(ROOT, "results", run, "best.pt"), map_location=DEV, weights_only=False); args = ck["args"]
    dec = copy.deepcopy(sam.sam_mask_decoder); dec.load_state_dict(ck["decoder"]); dec = dec.to(DEV).eval()
    fusion = Fusion(args["fusion"]).to(DEV).eval(); fusion.load_state_dict(ck["fusion"])
    return dec, fusion, args

t0 = time.time()
tl = list(rows_t.itertuples())
for run in a.runs.split(","):
    # "L_late_s<k>" = late fusion of P_sept02_s<k> and P_sept28_s<k> (each on its own date)
    heads = [load_head(r) for r in ((f"P_sept02_s{run[-1]}", f"P_sept28_s{run[-1]}") if run.startswith("L_late_s") else (run,))]
    two = any(h[2]["fusion"] != "none" for h in heads)
    variants = ["normal"] + ([v for v in a.variants.split(",") if v != "normal"] if two else [])
    for g in map(int, a.grids.split(",")):
        pts = np.stack(np.meshgrid(np.arange(g // 2, 1024, g), np.arange(g // 2, 1024, g)), -1).reshape(-1, 2).astype(np.float32)
        for v in variants:
            fo = os.path.join(OUT, f"{a.split}__{run}__{v}__g{g}.csv")
            if os.path.exists(fo): print(f"{run} {v} grid {g}: done already"); continue
            t1 = time.time(); res = []
            for i, t in enumerate(tl):
                cid512 = np.load(os.path.join(TILES, f"z{t.zone}", t.tile + ".npz"))["crown_id"][1::2, 1::2].astype(np.int64)
                if not (cid512 > 0).any(): continue
                ld = lambda tt, d: torch.load(os.path.join(FEAT, f"z{tt.zone}", f"{tt.tile}_{d}.pt"))
                members = []
                for dec, fusion, args in heads:
                    main, second = args["main"], args.get("second", "sept28")
                    f2 = None if args["fusion"] == "none" else {"normal": lambda: ld(t, second), "dup": lambda: ld(t, "sept02"),
                                                              "other": lambda: ld(tl[(i + 1) % len(tl)], second)}[v]()
                    members.append((dec, fusion, args, ld(t, main), f2))
                lab = paint(*decode_points(members, pts), a.tau, a.stab, MIN_AREA)
                od = os.path.join(OUT, "outlines", f"{a.split}__{run}__{v}__g{g}"); os.makedirs(od, exist_ok=True)   # for rescoring
                np.savez_compressed(os.path.join(od, f"z{t.zone}_{t.tile}.npz"), outlines=lab.astype(np.uint16))
                r_ = score_tile(lab, cid512); r_.update(pair_scores(lab, cid512, t.zone)); r_.update(zone=t.zone, tile=t.tile); res.append(r_)
            pd.DataFrame(res).to_csv(fo, index=False); q = summarise(res)
            print(f"{run:12s} {v:6s} grid {g * 5 / 100:.1f} m: separated {q['separated']:.3f} (diff {q['separated_diff']:.3f}, same {q['separated_same']:.3f}) "
                  f"merged {q['merged_pairs']:.3f} (diff {q['merged_diff']:.3f}, same {q['merged_same']:.3f}) | F1 {q['F1']:.3f} | {(time.time() - t1) / 60:.1f} min", flush=True)
print(f"done in {(time.time() - t0) / 60:.1f} min")
