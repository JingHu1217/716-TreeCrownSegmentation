"""Quick check of the finished runs (test zone 3, the same shifted boxes as in training/testing):

1. Touching crowns: for every crown that touches a neighbour, how well is the SHARED edge drawn, and how much
   does the outline spill into the neighbour? Split by pair type: different species ("mixed") vs same species.
2. How much each fusion block "switched on": how much it changed the grid the head sees (0 = ignored Sept 28).

Usage:  python analyze_touching.py               (all runs in data\\results that have best.pt + summary.csv)
Output: data\\results\\analysis_touching\\  (pairs.csv, summary_touching.csv, compare_vs_B1_sept02.csv, fusion_strength.csv)
"""
import os, copy, time, argparse
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, cv2
from samcore import load_sam, decode, to_masks, tile_crowns
try:
    from fine_branch import FineBranch          # only needed for old colour-change runs (archived)
except ImportError:
    FineBranch = None

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
ap.add_argument("--runs", nargs="*", default=None)
ap.add_argument("--ref", default="B1_sept02")
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = dict(device_type="cuda", dtype=torch.bfloat16, enabled=DEV == "cuda")
TILES, FEAT, RES = (os.path.join(a.root, d) for d in ("tiles", "features", "results"))
OUT = os.path.join(RES, "analysis_touching"); os.makedirs(OUT, exist_ok=True)
t0 = time.time()


class Fusion(nn.Module):  # same layers and names as in train_fusion.py, so the saved weights load
    def __init__(self, kind, C=256):
        super().__init__(); self.kind = kind
        if kind in ("concat", "diff"):
            self.mix = nn.Conv2d(2 * C, C, 1)
        elif kind == "attn":
            self.score = nn.Sequential(nn.Conv2d(2 * C, 64, 1), nn.GELU(), nn.Conv2d(64, 2, 1))
            self.gate = nn.Parameter(torch.zeros(1))
        elif kind in ("taf", "taf_ms"):
            self.offsets = [(dy, dx) for dil in (1, 2) for dy in (-dil, 0, dil) for dx in (-dil, 0, dil) if (dy, dx) != (0, 0)]
            self.proj = nn.Sequential(nn.Conv2d(C, 64, 1), nn.GroupNorm(8, 64), nn.GELU(), nn.Conv2d(64, 64, 1))
            self.mix = nn.Conv2d(2 * C + len(self.offsets), C, 1)
            if kind == "taf_ms":
                self.proj_hr = nn.Sequential(nn.Conv2d(64, 32, 1), nn.GroupNorm(8, 32), nn.GELU(), nn.Conv2d(32, 32, 1))
                self.mix_hr = nn.Conv2d(2 * 64 + len(self.offsets), 64, 1)

    def affinity(self, e1, e2, proj=None):
        d = F.normalize((proj or self.proj)(e2 - e1), dim=1)
        dp = F.pad(d, (2, 2, 2, 2), mode="replicate"); H, W = d.shape[-2:]
        return torch.cat([(d * dp[:, :, 2 + dy:2 + dy + H, 2 + dx:2 + dx + W]).sum(1, keepdim=True)
                          for dy, dx in self.offsets], 1)

    def fuse_hr(self, h1, h2):
        if self.kind != "taf_ms": return h1
        return h1 + self.mix_hr(torch.cat([h1, h2, self.affinity(h1, h2, self.proj_hr)], 1))

    def forward(self, e1, e2=None):
        k = self.kind
        if k == "none": return e1
        if k == "avg": return (e1 + e2) / 2
        if k == "concat": return e1 + self.mix(torch.cat([e1, e2], 1))
        if k == "diff": return e1 + self.mix(torch.cat([e1, (e2 - e1).abs()], 1))
        if k == "attn":
            w = torch.softmax(self.score(torch.cat([e1, e2], 1)), 1)
            return e1 + self.gate * (w[:, :1] * e1 + w[:, 1:] * e2 - e1)
        return e1 + self.mix(torch.cat([e1, e2, self.affinity(e1, e2)], 1))


# ---------------------------------------------------------------- load the runs
runs = a.runs or sorted(d for d in os.listdir(RES)
                        if os.path.exists(os.path.join(RES, d, "best.pt")) and os.path.exists(os.path.join(RES, d, "summary.csv")))
runs = sorted(runs, key=lambda r: (r != a.ref, r))
sam = load_sam("sam2.1_b.pt", DEV)
models = {}
for r in runs:
    ck = torch.load(os.path.join(RES, r, "best.pt"), map_location=DEV, weights_only=False)
    dec = copy.deepcopy(sam.sam_mask_decoder); dec.load_state_dict(ck["decoder"]); dec.to(DEV).eval()
    fus = Fusion(ck["args"]["fusion"]); fus.load_state_dict(ck["fusion"]); fus.to(DEV).eval()
    fm = ck["args"].get("fine", "none"); fb = None
    if fm != "none":
        fb = FineBranch(fm); fb.load_state_dict(ck["fine"]); fb.to(DEV).eval()
    models[r] = dict(dec=dec, fus=fus, fine=fb, kind=ck["args"]["fusion"], main=ck["args"]["main"], second=ck["args"]["second"])
print("runs:", ", ".join(f"{r} ({m['kind']}{'+' + m['fine'].mode if m['fine'] else ''})" for r, m in models.items()), flush=True)

tiles = pd.read_csv(os.path.join(TILES, "tiles.csv")); tiles = tiles[tiles.split == "test"]
prompts = torch.load(os.path.join(FEAT, "eval_prompts.pt"), weights_only=False)
tp = pd.read_csv(os.path.join(TILES, "touching_pairs.csv"))
crowns = pd.read_csv(os.path.join(TILES, "crowns.csv"))
group = {(z, c): g for z, c, g in zip(crowns.zone, crowns.cid, crowns.group)}
ptype = {}
for z, ca, cb, t in zip(tp.zone, tp.cid_a, tp.cid_b, tp.pair_type):
    ptype[(z, ca, cb)] = t; ptype[(z, cb, ca)] = t

K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))      # 2 px = 10 cm tolerance, as in the edge score
K21 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))   # 10 px = 50 cm band around the shared edge
u8 = lambda m: m.astype(np.uint8)
edge = lambda m: (u8(m) - cv2.erode(u8(m), np.ones((3, 3), np.uint8))) > 0
dil = lambda m, k: cv2.dilate(u8(m), k) > 0

# ---------------------------------------------------------------- main loop
rows, strength = [], []
with torch.no_grad():
    for ti, t in enumerate(tiles.itertuples()):
        p = prompts.get((t.zone, t.tile))
        if p is None or len(p["ids"]) == 0: continue
        cid = np.load(os.path.join(TILES, f"z{t.zone}", t.tile + ".npz"))["crown_id"]
        present = set(np.unique(cid[cid > 0]).tolist())
        # pair geometry (same for every run)
        pairs = []
        for i, ca in enumerate(p["ids"]):
            for cb in present:
                key = (t.zone, ca, cb)
                if cb == ca or key not in ptype: continue
                ga = cid == ca; gb = cid == cb
                ys, xs = np.nonzero(ga | gb)
                y0, y1, x0, x1 = max(ys.min() - 15, 0), min(ys.max() + 16, 1024), max(xs.min() - 15, 0), min(xs.max() + 16, 1024)
                ga, gb = ga[y0:y1, x0:x1], gb[y0:y1, x0:x1]
                shared = edge(ga) & dil(gb, K5)
                if shared.sum() < 10: continue                      # touch in the polygons but not in the 5 cm raster
                pairs.append(dict(i=i, ca=ca, cb=cb, win=(y0, y1, x0, x1), gb=gb, shared=shared, band=dil(shared, K21),
                                  ga_edge_d=dil(edge(ga), K5), ga_area=ga.sum(), shared_len=int(shared.sum()),
                                  pair_type=ptype[key], groups="-".join(sorted([group.get((t.zone, ca), "?"), group.get((t.zone, cb), "?")]))))
        feats = {d: torch.load(os.path.join(FEAT, f"z{t.zone}", f"{t.tile}_{d}.pt")) for d in ("sept02", "sept28")}
        cpath = os.path.join(a.root, "change", f"z{t.zone}", t.tile + ".pt")
        cmap = torch.load(cpath).to(DEV) if any(m["fine"] for m in models.values()) else None
        for r, m in models.items():
            e1 = feats[m["main"]]["embed"].to(DEV).float()[None]
            two = m["kind"] != "none"
            e2 = feats[m["second"]]["embed"].to(DEV).float()[None] if two else None
            hr0, hr1 = feats[m["main"]]["hr0"].to(DEV), feats[m["main"]]["hr1"].to(DEV)
            if m["kind"] == "taf_ms":
                hr1 = m["fus"].fuse_hr(hr1.float()[None], feats[m["second"]]["hr1"].to(DEV).float()[None])[0]
            if m["fine"] is not None:
                with torch.autocast(**AMP):
                    hr0, hr1 = m["fine"](cmap, hr0, hr1)
            emb = m["fus"](e1, e2)
            if two:
                strength.append(dict(run=r, tile=t.tile, rel_change=((emb - e1).norm() / e1.norm()).item()))
            masks = []
            for s in range(0, len(p["ids"]), 64):
                with torch.autocast(**AMP):
                    lg, _ = decode(sam, emb[0], hr0, hr1, p["jitter"][s:s + 64], decoder=m["dec"])
                masks.append(to_masks(lg).cpu().numpy())
            masks = np.concatenate(masks)
            for q in pairs:
                y0, y1, x0, x1 = q["win"]; pa = masks[q["i"]][y0:y1, x0:x1]
                bp = edge(pa); bp_band = bp & q["band"]
                rec = (q["shared"] & dil(bp, K5)).sum() / q["shared_len"]
                prec = (bp_band & q["ga_edge_d"]).sum() / bp_band.sum() if bp_band.sum() else 0.0
                rows.append(dict(run=r, tile=t.tile, cid=q["ca"], neighbour=q["cb"], pair_type=q["pair_type"], groups=q["groups"],
                                 shared_len_px=q["shared_len"],
                                 shared_edge=0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec),
                                 spill=(pa & q["gb"]).sum() / q["ga_area"]))
        print(f"tile {ti + 1}/{len(tiles)}  [{(time.time() - t0) / 60:.1f} min]", flush=True)

df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "pairs.csv"), index=False)

# ---------------------------------------------------------------- summaries
summ = df.groupby(["run", "pair_type"]).agg(pairs=("shared_edge", "size"), shared_edge=("shared_edge", "mean"),
                                            spill_pct=("spill", lambda s: 100 * s.mean())).round(4)
summ.to_csv(os.path.join(OUT, "summary_touching.csv"))

rng = np.random.default_rng(0); comp = []
ref = df[df.run == a.ref].set_index(["tile", "cid", "neighbour"])[["shared_edge", "spill"]]
for r in runs:
    if r == a.ref: continue
    j = df[df.run == r].set_index(["tile", "cid", "neighbour"])[["shared_edge", "spill", "pair_type"]].join(ref, rsuffix="_ref").reset_index()
    j["d_edge"] = j.shared_edge - j.shared_edge_ref; j["d_spill"] = 100 * (j.spill - j.spill_ref)
    for pt in ("mixed", "same"):
        x = j[j.pair_type == pt]; g = x.groupby("tile")[["d_edge", "d_spill"]].agg(["sum", "count"]); n = len(g)
        bs = []
        for _ in range(a.boot):                                   # resample whole tiles (crowns in a tile are not independent)
            gg = g.iloc[rng.integers(0, n, n)]
            bs.append(gg[("d_edge", "sum")].sum() / gg[("d_edge", "count")].sum())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        comp.append(dict(run=r, pair_type=pt, pairs=len(x), d_shared_edge=round(x.d_edge.mean(), 4), ci_low=round(lo, 4), ci_high=round(hi, 4),
                         d_spill_pct=round(x.d_spill.mean(), 3), share_better=round((x.d_edge > 0).mean(), 3)))
comp = pd.DataFrame(comp); comp.to_csv(os.path.join(OUT, "compare_vs_" + a.ref + ".csv"), index=False)

fs = pd.DataFrame(strength)
if len(fs):
    fs = fs.groupby("run").rel_change.mean().mul(100).round(2).rename("grid_change_pct").reset_index()
    fs.to_csv(os.path.join(OUT, "fusion_strength.csv"), index=False)

pd.set_option("display.width", 200)
print("\n=== Shared edge of touching crowns (higher = better) and spill into the neighbour (% of own crown, lower = better)")
print(summ.to_string())
print(f"\n=== Change vs {a.ref} (different species = mixed, same species = same); 95% range from resampling tiles")
print(comp.to_string(index=False))
if len(fs):
    print("\n=== How much each fusion block changed the grid the head sees (% of its size; 0 = ignored Sept 28)")
    print(fs.to_string(index=False))
print(f"\nDone in {(time.time() - t0) / 60:.1f} min -> {OUT}")
