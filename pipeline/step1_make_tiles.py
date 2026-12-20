# Step 1: cut the Quebec Trees orthomosaic into 51.2 m tiles (5 cm) and burn the reference crowns into crown-ID rasters.
# (Code for "Temporal Affinity: Adding a Temporal Dimension to the Segment Anything Model for Tree Crown Delineation"; commands in README.md, Set A)
"""Step 1 of the SAM fusion study: cut matching Sept 2 / Sept 28 tiles + crown-ID masks.

Runs with ArcGIS Pro's Python (arcpy, numpy, Pillow - nothing to install).
For each zone: lay a grid of 51.2 m tiles over the labelled area, read both dates at native
resolution (~1.87 cm) and shrink to 5 cm (1024 x 1024 px, box averaging), and burn the
hand-drawn crowns into a crown-ID raster (0 = no labelled crown, k = crown id = shapefile FID + 1).
Output: D:\\QuebecTrees\\tiles\\z{zone}\\r{row}_c{col}.npz  + tiles.csv + preview JPGs.
Safe to re-run: finished tiles are skipped.
"""
import os, csv, time
import numpy as np
from PIL import Image
import arcpy

ROOT = r"D:\QuebecTrees\extracted"
OUT = r"D:\QuebecTrees\tiles"
DATES = {"sept02": "2021-09-02", "sept28": "2021-09-28"}
RES, PX = 0.05, 1024             # 5 cm, 1024 px  -> 51.2 m tiles
T = RES * PX
MIN_VALID = 0.90                  # both dates must have image data on >= 90% of the tile
ZONES = [1, 2, 3]
arcpy.env.overwriteOutput = True

def split_of(zone, r, c):
    if zone == 3:
        return "test"
    return "val" if ((r // 2) + (c // 2)) % 7 == 0 else "train"   # spatial 2x2-tile blocks

os.makedirs(os.path.join(OUT, "work"), exist_ok=True)
rows_out = []
t_start = time.time()
for z in ZONES:
    zdir = os.path.join(OUT, f"z{z}"); os.makedirs(zdir, exist_ok=True)
    rasters = {k: arcpy.Raster(os.path.join(ROOT, "rgb", f"{d}-sbl-z{z}-rgb-cog.tif")) for k, d in DATES.items()}
    shp = os.path.join(ROOT, "labels", "shapefile", f"Z{z}_polygons.shp")

    # grid over the labelled area, inside both images
    pe = arcpy.Describe(shp).extent
    x0 = max([pe.XMin] + [r.extent.XMin for r in rasters.values()])
    y0 = max([pe.YMin] + [r.extent.YMin for r in rasters.values()])
    x1 = min([pe.XMax] + [r.extent.XMax for r in rasters.values()])
    y1 = min([pe.YMax] + [r.extent.YMax for r in rasters.values()])
    ncol, nrow = int(np.ceil((x1 - x0) / T)), int(np.ceil((y1 - y0) / T))
    gx0, gy1 = x0, y0 + nrow * T                     # grid top-left
    print(f"\n=== zone {z}: grid {nrow} x {ncol} tiles of {T} m ===")

    # crown-ID raster at 5 cm, aligned with the grid
    inst_tif = os.path.join(OUT, "work", f"crown_id_z{z}.tif")
    if not arcpy.Exists(inst_tif):
        fc = arcpy.management.CopyFeatures(shp, rf"memory\z{z}")[0]
        arcpy.management.AddField(fc, "cid", "LONG")
        oid = arcpy.Describe(fc).OIDFieldName                      # memory copy: 1..n in shapefile order
        arcpy.management.CalculateField(fc, "cid", f"!{oid}!", "PYTHON3")
        with arcpy.EnvManager(extent=arcpy.Extent(gx0, gy1 - nrow * T, gx0 + ncol * T, gy1),
                              outputCoordinateSystem=arcpy.Describe(shp).spatialReference):
            arcpy.conversion.PolygonToRaster(fc, "cid", inst_tif, "CELL_CENTER", "NONE", RES)
        print("crown-ID raster written:", inst_tif)
    inst_r = arcpy.Raster(inst_tif)

    for r in range(nrow):
        for c in range(ncol):
            name = f"r{r:02d}_c{c:02d}"
            npz = os.path.join(zdir, name + ".npz")
            llx, lly = gx0 + c * T, gy1 - (r + 1) * T
            if os.path.exists(npz):
                d = np.load(npz); rows_out.append(dict(zone=z, tile=name, xmin=llx, ymin=lly, n_crowns=int(d["n_crowns"]),
                         labelled_frac=float(d["labelled_frac"]), valid_frac=float(d["valid_frac"]), split=split_of(z, r, c)))
                continue
            inst = arcpy.RasterToNumPyArray(inst_r, arcpy.Point(llx, lly), PX, PX, nodata_to_value=0).astype(np.int32)
            if inst.max() == 0:
                continue                                   # no labelled crowns here
            imgs, valid = {}, np.ones((PX, PX), bool)
            for k, ras in rasters.items():
                n = int(round(T / ras.meanCellWidth))
                a = arcpy.RasterToNumPyArray(ras, arcpy.Point(llx, lly), n, n, nodata_to_value=0)
                rgb = Image.fromarray(np.moveaxis(a[:3], 0, -1).astype(np.uint8)).resize((PX, PX), Image.BOX)
                alpha = Image.fromarray(((a[3] > 0) * 255).astype(np.uint8)).resize((PX, PX), Image.NEAREST)
                imgs[k] = np.asarray(rgb); valid &= np.asarray(alpha) > 0
            vf = float(valid.mean())
            if vf < MIN_VALID:
                continue
            ids = np.unique(inst[inst > 0])
            lf = float((inst > 0).mean())
            np.savez_compressed(npz, sept02=imgs["sept02"], sept28=imgs["sept28"], crown_id=inst.astype(np.int16),
                                valid=valid, xmin=llx, ymin=lly, res=RES, zone=z, crown_ids=ids,
                                n_crowns=len(ids), labelled_frac=lf, valid_frac=vf)
            rows_out.append(dict(zone=z, tile=name, xmin=llx, ymin=lly, n_crowns=len(ids),
                                 labelled_frac=lf, valid_frac=vf, split=split_of(z, r, c)))
            if len([q for q in rows_out if q["zone"] == z]) <= 4:      # a few previews per zone
                prev = np.concatenate([imgs["sept02"], imgs["sept28"]], axis=1)
                Image.fromarray(prev).resize((1024, 512)).save(os.path.join(OUT, f"preview_z{z}_{name}.jpg"), quality=85)
            print(f"  z{z} {name}: {len(ids):4d} crowns, labelled {lf:.0%}, valid {vf:.0%}   [{(time.time()-t_start)/60:.1f} min]")

with open(os.path.join(OUT, "tiles.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)
for s in ("train", "val", "test"):
    sel = [q for q in rows_out if q["split"] == s]
    print(f"{s:5s}: {len(sel):4d} tiles, {sum(q['n_crowns'] for q in sel):6d} crown pieces")
print(f"\nDone in {(time.time()-t_start)/60:.1f} min -> {OUT}")
