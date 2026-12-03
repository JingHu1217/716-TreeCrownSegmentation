"""Reproduction check on the rebuilt tiles: plain SAM and Jing's two fine-tuned heads on the test zone,
with the fixed boxes in features\\eval_prompts.pt. Compare with her published numbers (IoU / edge score, jitter):
  plain Sept 2 0.751 / 0.617 (tight 0.759 / 0.629), plain Sept 28 0.679 / 0.475 (tight 0.688 / 0.484),
  fine-tuned Sept 2 0.798 / 0.709 (tight 0.811 / 0.733), fine-tuned Sept 28 0.732 / 0.533.
Usage (PYTHONPATH = repo\\code):  python repro_check.py REPO [ROOT]      Output: ROOT\\results\\repro_check\\
"""
import os, sys, copy
import numpy as np, pandas as pd, torch
from samcore import load_sam, decode, to_masks, score

REPO = sys.argv[1]
ROOT = sys.argv[2] if len(sys.argv) > 2 else r"D:\QuebecTrees"
TILES, FEAT = os.path.join(ROOT, "tiles"), os.path.join(ROOT, "features")
OUT = os.path.join(ROOT, "results", "repro_check"); os.makedirs(OUT, exist_ok=True)
DEV = "cuda"
sam = load_sam("sam2.1_b.pt", DEV)
decs = {("plain", d): None for d in ("sept02", "sept28")}
for d in ("sept02", "sept28"):
    ck = torch.load(os.path.join(REPO, "weights", f"sam_head_{d}.pt"), map_location=DEV, weights_only=False)
    dec = copy.deepcopy(sam.sam_mask_decoder); dec.load_state_dict(ck["decoder"]); decs[("finetuned", d)] = dec.to(DEV).eval()

tiles = pd.read_csv(os.path.join(TILES, "tiles.csv"))
prompts = torch.load(os.path.join(FEAT, "eval_prompts.pt"), weights_only=False)
rows = []
with torch.no_grad():
    for t in tiles[tiles.split == "test"].itertuples():
        p = prompts.get((t.zone, t.tile))
        if p is None or len(p["ids"]) == 0: continue
        cid = np.load(os.path.join(TILES, f"z{t.zone}", t.tile + ".npz"))["crown_id"]
        for d in ("sept02", "sept28"):
            f = torch.load(os.path.join(FEAT, f"z{t.zone}", f"{t.tile}_{d}.pt"))
            for model in ("plain", "finetuned"):
                for ptype in ("tight", "jitter"):
                    for s in range(0, len(p["ids"]), 64):
                        kw = {} if decs[(model, d)] is None else dict(decoder=decs[(model, d)])
                        lg, _ = decode(sam, f["embed"].to(DEV).float(), f["hr0"].to(DEV), f["hr1"].to(DEV), p[ptype][s:s + 64], **kw)
                        for k, m in enumerate(to_masks(lg).cpu().numpy()):
                            c = p["ids"][s + k]
                            rows.append(dict(tile=t.tile, cid=c, model=model, date=d, prompt=ptype, **score(m, cid == c)))
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "test_per_crown.csv"), index=False)
summ = df.groupby(["model", "date", "prompt"]).agg(crowns=("iou", "size"), mean_iou=("iou", "mean"), mean_bf=("bf", "mean")).round(3)
summ.to_csv(os.path.join(OUT, "summary.csv"))
print(summ.to_string())
