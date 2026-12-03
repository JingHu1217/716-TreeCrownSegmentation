"""Late fusion: run the Sept 2 model on Sept 2 features and the Sept 28 model on Sept 28 features,
average the two outlines (mask logits), and score on validation + test with the fixed boxes.
Needs the two heads: results\\B1_<date>\\best.pt, or weights\\sam_head_<date>.pt.  Output: results\\L1_late\\
"""
import os, sys, copy, argparse
import numpy as np, pandas as pd, torch
from samcore import load_sam, decode, to_masks, score

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
a = ap.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
TILES, FEAT, RES = (os.path.join(a.root, d) for d in ("tiles", "features", "results"))
OUT = os.path.join(RES, "L1_late"); os.makedirs(OUT, exist_ok=True)

sam = load_sam("sam2.1_b.pt", DEV)
decs = {}
for d in ("sept02", "sept28"):
    p = os.path.join(RES, f"B1_{d}", "best.pt")
    if not os.path.exists(p):                     # fall back to the heads stored on GitHub
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "weights", f"sam_head_{d}.pt")
    print("using", p)
    ck = torch.load(p, map_location=DEV, weights_only=False)
    dec = copy.deepcopy(sam.sam_mask_decoder); dec.load_state_dict(ck["decoder"]); decs[d] = dec.to(DEV).eval()

tiles = pd.read_csv(os.path.join(TILES, "tiles.csv"))
prompts = torch.load(os.path.join(FEAT, "eval_prompts.pt"), weights_only=False)
rows = []
with torch.no_grad():
    for t in tiles[tiles.split.isin(["val", "test"])].itertuples():
        p = prompts.get((t.zone, t.tile))
        if p is None or len(p["ids"]) == 0: continue
        cid = np.load(os.path.join(TILES, f"z{t.zone}", t.tile + ".npz"))["crown_id"]
        f = {d: torch.load(os.path.join(FEAT, f"z{t.zone}", f"{t.tile}_{d}.pt")) for d in decs}
        for ptype in ("tight", "jitter"):
            for s in range(0, len(p["ids"]), 64):
                lg = [decode(sam, f[d]["embed"].to(DEV).float(), f[d]["hr0"].to(DEV), f[d]["hr1"].to(DEV),
                             p[ptype][s:s + 64], decoder=decs[d])[0] for d in decs]
                masks = to_masks((lg[0] + lg[1]) / 2).cpu().numpy()
                for k, m in enumerate(masks):
                    c = p["ids"][s + k]
                    rows.append(dict(split=t.split, tile=t.tile, cid=c, prompt=ptype, **score(m, cid == c)))
df = pd.DataFrame(rows)
for s in ("val", "test"):
    df[df.split == s].drop(columns="split").to_csv(os.path.join(OUT, f"{s}_per_crown.csv"), index=False)
summ = df.groupby(["split", "prompt"]).agg(crowns=("iou", "size"), mean_iou=("iou", "mean"),
       iou_ge_05=("iou", lambda x: (x >= .5).mean()), mean_bf=("bf", "mean"), median_area_err=("area_err", "median")).round(3)
summ.to_csv(os.path.join(OUT, "summary.csv"))
print("Late fusion (average of Sept 2 and Sept 28 models):\n", summ.to_string())
