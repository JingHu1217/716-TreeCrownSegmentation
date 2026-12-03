"""Port of Jing's tool/make_tiles.py (ArcGIS Pro / arcpy) to rasterio + geopandas, for machines without ArcGIS.

Same grid rule, tile size, shrink method (PIL BOX), crown-ID rule (cell centre, id = row order + 1),
valid rule (>= 90% image data on both dates) and split rule. Paths differ: reads
  ROOT\\raw\\<date>\\zone<z>\\<date>-sbl-z<z>-rgb-cog.tif  and  ROOT\\raw\\Z<z>_polygons.gpkg
writes ROOT\\tiles\\z<z>\\r<row>_c<col>.npz + tiles.csv.   Usage: python make_tiles_rasterio.py [ROOT]
Jing's run gave: 201 tiles (train 152 / val 16 / test 33); zone 3 has 5,253 crown pieces, 4,058 whole crowns.
"""
import os, sys, csv, time
import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
from rasterio.transform import from_origin
import geopandas as gpd
from shapely.geometry import box

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("TREECROWN_ROOT", r"D:\QuebecTrees")
RAW, OUT = os.path.join(ROOT, "raw"), os.path.join(ROOT, "tiles")
DATES = {"sept02": "2021-09-02", "sept28": "2021-09-28"}
RES, PX = 0.05, 1024
T = RES * PX
MIN_VALID = 0.90
ZONES = [1, 2, 3]
Image.MAX_IMAGE_PIXELS = None


def split_of(zone, r, c):
    if zone == 3:
        return "test"
    return "val" if ((r // 2) + (c // 2)) % 7 == 0 else "train"


rows_out, t_start = [], time.time()
for z in ZONES:
    zdir = os.path.join(OUT, f"z{z}"); os.makedirs(zdir, exist_ok=True)
    rasters = {k: rasterio.open(os.path.join(RAW, d, f"zone{z}", f"{d}-sbl-z{z}-rgb-cog.tif")) for k, d in DATES.items()}
    gdf = gpd.read_file(os.path.join(RAW, f"Z{z}_polygons.gpkg"))
    for k, ras in rasters.items():
        assert ras.crs == gdf.crs, (k, ras.crs, gdf.crs)
    gdf["cid"] = np.arange(1, len(gdf) + 1)                    # arcpy memory copy: OID 1..n in file order
    sindex = gdf.sindex

    px0, py0, px1, py1 = gdf.total_bounds
    x0 = max([px0] + [r.bounds.left for r in rasters.values()])
    y0 = max([py0] + [r.bounds.bottom for r in rasters.values()])
    x1 = min([px1] + [r.bounds.right for r in rasters.values()])
    y1 = min([py1] + [r.bounds.top for r in rasters.values()])
    ncol, nrow = int(np.ceil((x1 - x0) / T)), int(np.ceil((y1 - y0) / T))
    gx0, gy1 = x0, y0 + nrow * T
    print(f"\n=== zone {z}: {len(gdf)} crowns, grid {nrow} x {ncol} tiles of {T} m, "
          f"cell {[round(r.res[0] * 100, 4) for r in rasters.values()]} cm ===", flush=True)

    for r in range(nrow):
        for c in range(ncol):
            name = f"r{r:02d}_c{c:02d}"
            npz = os.path.join(zdir, name + ".npz")
            llx, lly = gx0 + c * T, gy1 - (r + 1) * T
            if os.path.exists(npz):
                d = np.load(npz); rows_out.append(dict(zone=z, tile=name, xmin=llx, ymin=lly, n_crowns=int(d["n_crowns"]),
                         labelled_frac=float(d["labelled_frac"]), valid_frac=float(d["valid_frac"]), split=split_of(z, r, c)))
                continue
            hit = gdf.iloc[sindex.query(box(llx, lly, llx + T, lly + T))]
            if len(hit) == 0:
                continue
            inst = rasterize(((g, i) for g, i in zip(hit.geometry, hit.cid)), out_shape=(PX, PX),
                             transform=from_origin(llx, lly + T, RES, RES), fill=0, all_touched=False, dtype="int32")
            if inst.max() == 0:
                continue
            imgs, valid = {}, np.ones((PX, PX), bool)
            for k, ras in rasters.items():
                cw = ras.res[0]; n = int(round(T / cw))
                col0 = int(round((llx - ras.bounds.left) / cw))
                rowb = int(round((ras.bounds.top - lly) / ras.res[1]))            # bottom edge of the window
                a = ras.read([1, 2, 3, 4], window=Window(col0, rowb - n, n, n), boundless=True, fill_value=0)
                rgb = Image.fromarray(np.moveaxis(a[:3], 0, -1).astype(np.uint8)).resize((PX, PX), Image.BOX)
                alpha = Image.fromarray(((a[3] > 0) * 255).astype(np.uint8)).resize((PX, PX), Image.NEAREST)
                imgs[k] = np.asarray(rgb); valid &= np.asarray(alpha) > 0
            vf = float(valid.mean())
            if vf < MIN_VALID:
                continue
            ids = np.unique(inst[inst > 0]); lf = float((inst > 0).mean())
            np.savez_compressed(npz, sept02=imgs["sept02"], sept28=imgs["sept28"], crown_id=inst.astype(np.int16),
                                valid=valid, xmin=llx, ymin=lly, res=RES, zone=z, crown_ids=ids,
                                n_crowns=len(ids), labelled_frac=lf, valid_frac=vf)
            rows_out.append(dict(zone=z, tile=name, xmin=llx, ymin=lly, n_crowns=len(ids),
                                 labelled_frac=lf, valid_frac=vf, split=split_of(z, r, c)))
            if len([q for q in rows_out if q["zone"] == z]) <= 4:
                prev = np.concatenate([imgs["sept02"], imgs["sept28"]], axis=1)
                Image.fromarray(prev).resize((1024, 512)).save(os.path.join(OUT, f"preview_z{z}_{name}.jpg"), quality=85)
            print(f"  z{z} {name}: {len(ids):4d} crowns, labelled {lf:.0%}, valid {vf:.0%}   [{(time.time() - t_start) / 60:.1f} min]", flush=True)

with open(os.path.join(OUT, "tiles.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)
for s in ("train", "val", "test"):
    sel = [q for q in rows_out if q["split"] == s]
    print(f"{s:5s}: {len(sel):4d} tiles, {sum(q['n_crowns'] for q in sel):6d} crown pieces")
print(f"\nDone in {(time.time() - t_start) / 60:.1f} min -> {OUT}")
