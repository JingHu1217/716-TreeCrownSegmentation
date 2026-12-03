"""Add a third photo date (e.g. Oct 7) to the existing tile grid, without touching the existing tile files. 2026-12-01.

For every tile in tiles\\tiles.csv (same grid, same split as Sept 2 / Sept 28):
  1. cut the new date's 1024 x 1024 window at 5 cm exactly as make_tiles_rasterio.py does
     -> tiles\\z<z>\\<tile>_<key>.npz  (img, valid, valid_frac)
  2. alignment against Sept 2: phase correlation of the grey images (sub-pixel), also Sept 28 vs Sept 2 as reference
     -> results\\date_<key>\\alignment.csv
  3. SAM features (frozen encoder, as step3_cache_features.py) -> features\\z<z>\\<tile>_<key>.pt
  4. plain SAM on validation with the fixed boxes, the new date alone -> results\\date_<key>\\plain_sam_val.csv
  5. figure: 4 validation tiles, Sept 2 / Sept 28 / new date side by side -> results\\date_<key>\\side_by_side.jpg
Usage (from the data folder TREECROWN_ROOT): python second_date\\data_prep\\add_date.py REPO 2021-10-07 oct07     (finished tiles / features are skipped)
"""
import os, sys, time
import numpy as np, pandas as pd, torch, cv2, rasterio
from rasterio.windows import Window
from PIL import Image, ImageDraw, ImageFont

REPO, DATE, KEY = sys.argv[1], sys.argv[2], sys.argv[3]
ROOT = os.environ.get("TREECROWN_ROOT", r"D:\QuebecTrees")
sys.path.insert(0, os.path.join(REPO, "second_date"))
from samcore import load_sam, encode, decode, to_masks, score, tile_crowns

TILES, FEAT, RAW = (os.path.join(ROOT, d) for d in ("tiles", "features", "raw"))
OUT = os.path.join(ROOT, "results", f"date_{KEY}"); os.makedirs(OUT, exist_ok=True)
RES, PX = 0.05, 1024; T = RES * PX
Image.MAX_IMAGE_PIXELS = None
tiles = pd.read_csv(os.path.join(TILES, "tiles.csv"))
npz_path = lambda t: os.path.join(TILES, f"z{t.zone}", f"{t.tile}_{KEY}.npz")
t0 = time.time()

# ---- 1. tiles ----
for z in sorted(tiles.zone.unique()):
    ras = rasterio.open(os.path.join(RAW, DATE, f"zone{z}", f"{DATE}-sbl-z{z}-rgb-cog.tif"))
    for t in tiles[tiles.zone == z].itertuples():
        if os.path.exists(npz_path(t)): continue
        llx, lly = t.xmin, t.ymin                                     # same window rule as make_tiles_rasterio.py
        cw = ras.res[0]; n = int(round(T / cw))
        col0 = int(round((llx - ras.bounds.left) / cw)); rowb = int(round((ras.bounds.top - lly) / ras.res[1]))
        a = ras.read([1, 2, 3, 4], window=Window(col0, rowb - n, n, n), boundless=True, fill_value=0)
        rgb = np.asarray(Image.fromarray(np.moveaxis(a[:3], 0, -1).astype(np.uint8)).resize((PX, PX), Image.BOX))
        valid = np.asarray(Image.fromarray(((a[3] > 0) * 255).astype(np.uint8)).resize((PX, PX), Image.NEAREST)) > 0
        np.savez_compressed(npz_path(t), img=rgb, valid=valid, valid_frac=float(valid.mean()))
    print(f"zone {z}: tiles done, cell {ras.res[0] * 100:.2f} cm  [{(time.time() - t0) / 60:.1f} min]", flush=True)

# ---- 2. alignment (shift of the date against Sept 2, in pixels of 5 cm; Sept 28 as reference) ----
rows = []
for t in tiles.itertuples():
    base = np.load(os.path.join(TILES, f"z{t.zone}", t.tile + ".npz")); new = np.load(npz_path(t))
    g = lambda im: cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
    win = cv2.createHanningWindow((PX, PX), cv2.CV_32F)
    r = dict(zone=t.zone, tile=t.tile, split=t.split, valid_frac_new=float(new["valid_frac"]))
    for k, im in (("sept28", base["sept28"]), (KEY, new["img"])):
        (dx, dy), resp = cv2.phaseCorrelate(g(base["sept02"]), g(im), win)
        r[f"{k}_dx_cm"], r[f"{k}_dy_cm"], r[f"{k}_shift_cm"], r[f"{k}_peak"] = dx * 5, dy * 5, np.hypot(dx, dy) * 5, resp
    rows.append(r)
al = pd.DataFrame(rows); al.to_csv(os.path.join(OUT, "alignment.csv"), index=False)
print("\nAlignment against Sept 2 (cm), per zone: median / 90th percentile / max shift; tiles with <90% valid new-date pixels")
for z, g_ in al.groupby("zone"):
    print(f"  zone {z}: Sept 28 {g_.sept28_shift_cm.median():5.1f} / {g_.sept28_shift_cm.quantile(.9):5.1f} / {g_.sept28_shift_cm.max():5.1f}"
          f"   {KEY} {g_[f'{KEY}_shift_cm'].median():5.1f} / {g_[f'{KEY}_shift_cm'].quantile(.9):5.1f} / {g_[f'{KEY}_shift_cm'].max():5.1f}"
          f"   low-valid tiles {int((g_.valid_frac_new < 0.9).sum())}", flush=True)

# ---- 3. features ----
DEV = "cuda"; model = load_sam("sam2.1_b.pt", DEV); n_new = 0
for t in tiles.itertuples():
    fp = os.path.join(FEAT, f"z{t.zone}", f"{t.tile}_{KEY}.pt")
    if os.path.exists(fp): continue
    torch.save(encode(model, np.load(npz_path(t))["img"], DEV), fp); n_new += 1
print(f"\nfeatures: {n_new} new files  [{(time.time() - t0) / 60:.1f} min]", flush=True)

# ---- 4. plain SAM, validation, fixed boxes ----
prompts = torch.load(os.path.join(FEAT, "eval_prompts.pt"), weights_only=False)
rows = []
with torch.no_grad():
    for t in tiles[tiles.split == "val"].itertuples():
        p = prompts[(t.zone, t.tile)]; _, gts, _ = tile_crowns(np.load(os.path.join(TILES, f"z{t.zone}", t.tile + ".npz"))["crown_id"])
        for d in ("sept02", "sept28", KEY):
            f = torch.load(os.path.join(FEAT, f"z{t.zone}", f"{t.tile}_{d}.pt"))
            for ptype in ("tight", "jitter"):
                for s in range(0, len(p["ids"]), 64):
                    lg, _ = decode(model, f["embed"].to(DEV).float(), f["hr0"].to(DEV), f["hr1"].to(DEV), p[ptype][s:s + 64])
                    for k, m in enumerate(to_masks(lg).cpu().numpy()):
                        rows.append(dict(zone=t.zone, tile=t.tile, cid=p["ids"][s + k], date=d, prompt=ptype, **score(m, gts[s + k])))
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "plain_sam_val.csv"), index=False)
print("\nPlain SAM on validation (no fine-tuning):\n", df.groupby(["prompt", "date"]).agg(crowns=("iou", "size"), iou=("iou", "mean"), edge=("bf", "mean")).round(3).to_string())

# ---- 5. side-by-side figure (4 validation tiles with the most crowns), crown outlines in white ----
sel = tiles[tiles.split == "val"].sort_values("n_crowns", ascending=False).head(4)
panels = []
for t in sel.itertuples():
    base = np.load(os.path.join(TILES, f"z{t.zone}", t.tile + ".npz")); new = np.load(npz_path(t))
    edge = cv2.dilate((cv2.morphologyEx(base["crown_id"].astype(np.uint16), cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0).astype(np.uint8), np.ones((3, 3))) > 0
    row = []
    for im in (base["sept02"], base["sept28"], new["img"]):
        im = im.copy(); im[edge] = 255; row.append(cv2.resize(im, (640, 640), interpolation=cv2.INTER_AREA))
    panels.append(np.concatenate(row, 1))
fig = Image.fromarray(np.concatenate(panels, 0)); dr = ImageDraw.Draw(fig); font = ImageFont.load_default(size=26)
for i, lab in enumerate(("Sept 2", "Sept 28", DATE)):
    for j, t in enumerate(sel.itertuples()):
        dr.text((i * 640 + 8, j * 640 + 8), f"{lab}   zone {t.zone} {t.tile}", fill=(255, 255, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
fig.save(os.path.join(OUT, "side_by_side.jpg"), quality=88)
print(f"\nfigure -> {os.path.join(OUT, 'side_by_side.jpg')}\nDone in {(time.time() - t0) / 60:.1f} min")
