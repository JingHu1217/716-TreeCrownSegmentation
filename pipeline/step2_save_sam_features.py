# Step 2: run the frozen SAM 2.1 image encoder once per tile and save its features.
# (Code for "Temporal Affinity: Adding a Temporal Dimension to the Segment Anything Model for Tree Crown Delineation"; commands in README.md, Set A)
"""Step 2: run SAM's frozen image encoder ONCE on every tile and date, save the features,
fix the evaluation boxes, check the saved features reproduce baseline 0, and score plain SAM on validation.

Outputs (D:\\QuebecTrees\\):
  features\\z{zone}\\{tile}_{date}.pt   - half-precision {"embed","hr0","hr1"} (~8 MB each)
  features\\eval_prompts.pt            - fixed crown ids + tight/jittered boxes for val and test tiles
  results\\baseline0_val\\              - plain SAM on the validation tiles (per_crown.csv, summary.csv)
Usage: python pipeline/step2_save_sam_features.py [ROOT]   (default ROOT = D:\\QuebecTrees)
"""
import os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sam_helpers import load_sam, encode, decode, to_masks, score, tile_crowns, jitter_boxes

ROOT = sys.argv[1] if len(sys.argv) > 1 else r"D:\QuebecTrees"
TILES, FEAT = os.path.join(ROOT, "tiles"), os.path.join(ROOT, "features")
DATES = ["sept02", "sept28"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
tiles = pd.read_csv(os.path.join(TILES, "tiles.csv"))
model = load_sam("sam2.1_b.pt", DEV)
fpath = lambda t, d: os.path.join(FEAT, f"z{t.zone}", f"{t.tile}_{d}.pt")
load_tile = lambda t: np.load(os.path.join(TILES, f"z{t.zone}", t.tile + ".npz"))

# ---- 1. encode every tile and date once ----
t0 = time.time(); n_new = 0
for i, t in enumerate(tiles.itertuples()):
    os.makedirs(os.path.join(FEAT, f"z{t.zone}"), exist_ok=True)
    todo = [d for d in DATES if not os.path.exists(fpath(t, d))]
    if not todo:
        continue
    tile = load_tile(t)
    for d in todo:
        torch.save(encode(model, tile[d], DEV), fpath(t, d)); n_new += 1
    if (i + 1) % 10 == 0 or i == len(tiles) - 1:
        print(f"encoded {i + 1}/{len(tiles)} tiles  [{(time.time() - t0) / 60:.1f} min]", flush=True)
print(f"encoder done: {n_new} new feature files in {(time.time() - t0) / 60:.1f} min", flush=True)

# ---- 2. fixed evaluation prompts (test = exactly baseline 0's boxes; val = own seed) ----
prompts = {}
for split, seed in (("test", 0), ("val", 1)):
    rng = np.random.default_rng(seed)
    for t in tiles[tiles.split == split].itertuples():
        ids, _, tight = tile_crowns(load_tile(t)["crown_id"])
        prompts[(t.zone, t.tile)] = dict(split=split, ids=ids, tight=tight, jitter=jitter_boxes(tight, rng))
torch.save(prompts, os.path.join(FEAT, "eval_prompts.pt"))
print("eval prompts saved:", {s: sum(len(v["ids"]) for v in prompts.values() if v["split"] == s) for s in ("val", "test")}, "crowns")

def run_plain(t, date, ptype):
    tile = load_tile(t); p = prompts[(t.zone, t.tile)]
    f = torch.load(fpath(t, date))
    _, gts, _ = tile_crowns(tile["crown_id"])
    rows = []
    with torch.no_grad():
        for s in range(0, len(p["ids"]), 64):
            lg, _ = decode(model, f["embed"].to(DEV).float(), f["hr0"].to(DEV), f["hr1"].to(DEV), p[ptype][s:s + 64])
            masks = to_masks(lg).cpu().numpy()
            for k, m in enumerate(masks):
                rows.append(dict(tile=t.tile, cid=p["ids"][s + k], date=date, prompt=ptype, **score(m, gts[s + k])))
    return rows

# ---- 3. sanity check: saved features reproduce baseline 0 (test tiles, exact boxes, Sept 2) ----
b0_path = os.path.join(ROOT, "results", "baseline0", "per_crown.csv")
if os.path.exists(b0_path):
    b0 = pd.read_csv(b0_path)
    for t in tiles[tiles.split == "test"].head(3).itertuples():
        mine = pd.DataFrame(run_plain(t, "sept02", "tight")).iou.mean()
        ref = b0[(b0.tile == t.tile) & (b0.date == "sept02") & (b0.prompt == "tight")].iou.mean()
        print(f"sanity {t.tile}: from saved features IoU {mine:.4f} | baseline 0 IoU {ref:.4f}", flush=True)

# ---- 4. plain SAM on the validation tiles ----
out = os.path.join(ROOT, "results", "baseline0_val"); os.makedirs(out, exist_ok=True)
rows = []
for t in tiles[tiles.split == "val"].itertuples():
    for d in DATES:
        for ptype in ("tight", "jitter"):
            rows += run_plain(t, d, ptype)
df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "per_crown.csv"), index=False)
summ = df.groupby(["prompt", "date"]).agg(crowns=("iou", "size"), mean_iou=("iou", "mean"),
                                          mean_bf=("bf", "mean"), median_area_err=("area_err", "median")).round(3)
summ.to_csv(os.path.join(out, "summary.csv"))
print("\nPlain SAM on VALIDATION tiles:\n", summ.to_string())
print(f"\nStep 3 done in {(time.time() - t0) / 60:.1f} min")
