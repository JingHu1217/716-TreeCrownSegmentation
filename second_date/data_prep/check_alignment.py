import sys, glob, numpy as np, cv2, geopandas as gpd, pandas as pd
from shapely.geometry import box
from rasterio.features import rasterize
from rasterio.transform import from_origin
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

src, polys, out = sys.argv[1:4]
G = gpd.read_file(polys)
RES = 0.03  # common grid, 3 cm

def to_grid(a, cell, size):
    rgb = np.moveaxis(a[:3], 0, -1); alpha = a[3] > 0
    n = int(round(size / RES))
    # array covers [0, a.shape*cell]; resample so that pixel size = RES on the same ground origin
    sx = cell / RES
    M = np.array([[sx, 0, 0], [0, sx, n - a.shape[1] * sx]], np.float32)  # keep bottom-left anchored
    rgb = cv2.warpAffine(rgb, M, (n, n), flags=cv2.INTER_AREA)
    alpha = cv2.warpAffine(alpha.astype(np.uint8), M, (n, n), flags=cv2.INTER_NEAREST) > 0
    return rgb, alpha

def grad(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))

def shift(a, b):
    w = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, w)
    return dx, dy, resp

rows = []
for f in sorted(glob.glob(f"{src}/crop_*.npz")):
    z = np.load(f); size = float(z["size_m"]); x0, y0 = float(z["xmin"]), float(z["ymin"])
    a, am = to_grid(z["sept02"], z["cell"][0], size); b, bm = to_grid(z["sept28"], z["cell"][1], size)
    ga, gb = grad(a), grad(b)
    dx, dy, r = shift(ga, gb)
    # local shifts in a 3x3 grid of sub-windows
    n = ga.shape[0]; s = n // 3; loc = []
    for i in range(3):
        for j in range(3):
            ddx, ddy, rr = shift(ga[i*s:(i+1)*s, j*s:(j+1)*s], gb[i*s:(i+1)*s, j*s:(j+1)*s])
            if rr > 0.05: loc.append(np.hypot(ddx, ddy) * RES * 100)
    name = f.split("/")[-1][:-4]
    rows.append(dict(crop=name, dx_cm=dx * RES * 100, dy_cm=-dy * RES * 100,
                     shift_cm=np.hypot(dx, dy) * RES * 100, peak=r,
                     local_median_cm=np.median(loc) if loc else np.nan,
                     local_max_cm=np.max(loc) if loc else np.nan, n_local=len(loc),
                     valid_frac=min(am.mean(), bm.mean())))
    # figure: both dates, same polygons
    tr = from_origin(x0, y0 + size, RES, RES)
    sub = G[G.intersects(box(x0, y0, x0 + size, y0 + size))]
    fig, ax = plt.subplots(1, 2, figsize=(14, 7.2))
    for k, (img, ttl) in enumerate([(a, "Sept 2 (labels drawn on this date)"), (b, "Sept 28")]):
        ax[k].imshow(img, extent=(x0, x0 + size, y0, y0 + size))
        sub.boundary.plot(ax=ax[k], color="yellow", linewidth=0.8)
        ax[k].set_xlim(x0, x0 + size); ax[k].set_ylim(y0, y0 + size); ax[k].set_axis_off()
        ax[k].set_title(ttl, fontsize=13)
    fig.suptitle(f"{name}: Sept 28 shifted {rows[-1]['shift_cm']:.0f} cm vs Sept 2 (yellow = hand-drawn crowns, 30 m x 30 m)", fontsize=12)
    plt.tight_layout(); plt.savefig(f"{out}/{name}.png", dpi=90); plt.close()
df = pd.DataFrame(rows).round(2)
df.to_csv(f"{out}/alignment_shifts.csv", index=False)
print(df.to_string(index=False))
print("\nmedian whole-crop shift %.1f cm, max %.1f cm; median local %.1f cm" % (df.shift_cm.median(), df.shift_cm.max(), df.local_median_cm.median()))
