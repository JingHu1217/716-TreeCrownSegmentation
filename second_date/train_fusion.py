"""Step 4: fine-tune SAM's mask decoder (+ an optional fusion block) on the cached features.

Examples
  python train_fusion.py --name B1_sept02 --fusion none --main sept02          # baseline 1 (one photo)
  python train_fusion.py --name B1_sept28 --fusion none --main sept28          # one photo, Sept 28 (for late fusion)
  python train_fusion.py --name F6_taf    --fusion taf                         # two photos, Temporal Affinity
fusion: none | avg | concat | diff | attn | taf | taf_ms      (two-photo methods use Sept 2 as main + Sept 28 as second)

Trains on the train tiles (zones 1-2), checks the validation tiles after every epoch, keeps the epoch with the
best validation edge score, then scores that model ONCE on the zone-3 test tiles with the fixed boxes.
Output: D:\\QuebecTrees\\results\\<name>\\  (train_log.csv, best.pt, val_per_crown.csv, test_per_crown.csv, summary.csv)
"""
import os, sys, time, copy, argparse
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from samcore import load_sam, decode, to_masks, score, tile_crowns, jitter_boxes

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--fusion", default="none")
ap.add_argument("--main", default="sept02"); ap.add_argument("--second", default="sept28")
ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")); ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--crowns_per_step", type=int, default=16)
ap.add_argument("--aux", type=float, default=0.0, help="weight of the affinity loss (taf only)")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--max_train_tiles", type=int, default=0)
a = ap.parse_args()

torch.manual_seed(a.seed); np.random.seed(a.seed)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = dict(device_type="cuda", dtype=torch.bfloat16, enabled=DEV == "cuda")
TILES, FEAT = os.path.join(a.root, "tiles"), os.path.join(a.root, "features")
OUT = os.path.join(a.root, "results", a.name); os.makedirs(OUT, exist_ok=True)
TWO = a.fusion != "none"
dates = [a.main] + ([a.second] if TWO else [])
_logf = open(os.path.join(OUT, "run_log.txt"), "a", encoding="utf-8")
def log(*s):
    print(*s, flush=True); print(*s, file=_logf, flush=True)
log(f"run {a.name}: fusion={a.fusion} dates={dates} device={DEV}")


# ------------------------------------------------------------------ fusion blocks
class Fusion(nn.Module):
    """All learned variants start as 'main date only' (zero-initialised last layer or gate)."""
    def __init__(self, kind, C=256):
        super().__init__(); self.kind = kind
        if kind in ("concat", "diff"):
            self.mix = nn.Conv2d(2 * C, C, 1); nn.init.zeros_(self.mix.weight); nn.init.zeros_(self.mix.bias)
        elif kind == "attn":                                   # per-pixel weights over the two dates
            self.score = nn.Sequential(nn.Conv2d(2 * C, 64, 1), nn.GELU(), nn.Conv2d(64, 2, 1))
            self.gate = nn.Parameter(torch.zeros(1))
        elif kind in ("taf", "taf_ms"):                        # Temporal Affinity (+ multi-scale version)
            self.offsets = [(dy, dx) for dil in (1, 2) for dy in (-dil, 0, dil) for dx in (-dil, 0, dil) if (dy, dx) != (0, 0)]
            self.proj = nn.Sequential(nn.Conv2d(C, 64, 1), nn.GroupNorm(8, 64), nn.GELU(), nn.Conv2d(64, 64, 1))
            self.mix = nn.Conv2d(2 * C + len(self.offsets), C, 1); nn.init.zeros_(self.mix.weight); nn.init.zeros_(self.mix.bias)
            if kind == "taf_ms":                               # same idea on SAM's finer 0.4 m grid (64 ch, 128x128)
                self.proj_hr = nn.Sequential(nn.Conv2d(64, 32, 1), nn.GroupNorm(8, 32), nn.GELU(), nn.Conv2d(32, 32, 1))
                self.mix_hr = nn.Conv2d(2 * 64 + len(self.offsets), 64, 1)
                nn.init.zeros_(self.mix_hr.weight); nn.init.zeros_(self.mix_hr.bias)

    def affinity(self, e1, e2, proj=None):
        d = F.normalize((proj or self.proj)(e2 - e1), dim=1)              # change vector per cell
        dp = F.pad(d, (2, 2, 2, 2), mode="replicate"); H, W = d.shape[-2:]
        return torch.cat([(d * dp[:, :, 2 + dy:2 + dy + H, 2 + dx:2 + dx + W]).sum(1, keepdim=True)
                          for dy, dx in self.offsets], 1)                  # 16 cosine maps in [-1, 1]

    def fuse_hr(self, h1, h2):
        """taf_ms only: fuse the stride-8 high-res features of the two dates."""
        if self.kind != "taf_ms": return h1
        return h1 + self.mix_hr(torch.cat([h1, h2, self.affinity(h1, h2, self.proj_hr)], 1))

    def forward(self, e1, e2=None):
        k = self.kind
        if k == "none": return e1, None
        if k == "avg": return (e1 + e2) / 2, None
        if k == "concat": return e1 + self.mix(torch.cat([e1, e2], 1)), None
        if k == "diff": return e1 + self.mix(torch.cat([e1, (e2 - e1).abs()], 1)), None
        if k == "attn":
            w = torch.softmax(self.score(torch.cat([e1, e2], 1)), 1)
            return e1 + self.gate * (w[:, :1] * e1 + w[:, 1:] * e2 - e1), None
        A = self.affinity(e1, e2)
        return e1 + self.mix(torch.cat([e1, e2, A], 1)), A


# ------------------------------------------------------------------ data
tiles = pd.read_csv(os.path.join(TILES, "tiles.csv"))
prompts = torch.load(os.path.join(FEAT, "eval_prompts.pt"), weights_only=False)

def load_split(split, limit=0):
    rows = tiles[tiles.split == split]
    if limit: rows = rows.head(limit)
    data = []
    for t in rows.itertuples():
        cid = np.load(os.path.join(TILES, f"z{t.zone}", t.tile + ".npz"))["crown_id"]
        ids, _, tight = tile_crowns(cid)
        if len(ids) == 0: continue
        feats = {d: torch.load(os.path.join(FEAT, f"z{t.zone}", f"{t.tile}_{d}.pt")) for d in dates}
        data.append(dict(zone=t.zone, tile=t.tile, cid=torch.from_numpy(cid.astype(np.int32)), ids=ids,
                         tight=tight, feats=feats))
    return data

t0 = time.time()
train = load_split("train", a.max_train_tiles); val = load_split("val"); test = load_split("test")
log(f"loaded {len(train)} train / {len(val)} val / {len(test)} test tiles "
    f"({sum(len(x['ids']) for x in train)} train crowns) in {(time.time() - t0) / 60:.1f} min")

# ------------------------------------------------------------------ model
sam = load_sam("sam2.1_b.pt", DEV)                    # frozen: prompt encoder (+ encoder, unused)
decoder = copy.deepcopy(sam.sam_mask_decoder).to(DEV)
for n_, p in decoder.named_parameters():
    p.requires_grad_(not n_.startswith(("conv_s0", "conv_s1")))   # these were applied before caching
fusion = Fusion(a.fusion).to(DEV)
params = [p for p in decoder.parameters() if p.requires_grad] + list(fusion.parameters())
log(f"trainable parameters: decoder {sum(p.numel() for p in decoder.parameters() if p.requires_grad):,} "
    f"+ fusion {sum(p.numel() for p in fusion.parameters()):,}")
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)

def tile_inputs(x):
    f = x["feats"]; e1 = f[a.main]["embed"].to(DEV).float()[None]
    e2 = f[a.second]["embed"].to(DEV).float()[None] if TWO else None
    hr1 = f[a.main]["hr1"].to(DEV)
    if a.fusion == "taf_ms":
        hr1 = fusion.fuse_hr(hr1.float()[None], f[a.second]["hr1"].to(DEV).float()[None])[0]
    return e1, e2, f[a.main]["hr0"].to(DEV), hr1

def forward(x, boxes):
    e1, e2, hr0, hr1 = tile_inputs(x)
    emb, A = fusion(e1, e2)
    logits, iou = decode(sam, emb[0], hr0, hr1, boxes, decoder=decoder)
    return logits, iou, A

def seg_loss(logits, gt):
    up = F.interpolate(logits.float(), size=gt.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    p = torch.sigmoid(up); ce = F.binary_cross_entropy_with_logits(up, gt, reduction="none")
    pt = p * gt + (1 - p) * (1 - gt)
    focal = ((0.25 * gt + 0.75 * (1 - gt)) * (1 - pt) ** 2 * ce).mean((1, 2))
    dice = 1 - (2 * (p * gt).sum((1, 2)) + 1) / (p.sum((1, 2)) + gt.sum((1, 2)) + 1)
    with torch.no_grad():
        pm = up > 0; true_iou = (pm & (gt > 0.5)).sum((1, 2)) / ((pm | (gt > 0.5)).sum((1, 2)).clamp(min=1))
    return 20 * focal.mean() + dice.mean(), true_iou

def affinity_loss(A, cid):
    """Neighbouring 64x64 cells inside labelled crowns: same crown -> affinity 1, different crowns -> 0."""
    c = F.interpolate(cid[None, None].float(), size=(64, 64), mode="nearest")[0, 0].long()
    cp = F.pad(c, (2, 2, 2, 2), value=0); losses = []
    for k, (dy, dx) in enumerate(fusion.offsets):
        nb = cp[2 + dy:2 + dy + 64, 2 + dx:2 + dx + 64]; ok = (c > 0) & (nb > 0)
        if ok.any():
            target = (c == nb)[ok].float(); pred = ((A[0, k] + 1) / 2).clamp(1e-4, 1 - 1e-4)[ok]
            losses.append(F.binary_cross_entropy(pred.float(), target))
    return torch.stack(losses).mean() if losses else A.sum() * 0

@torch.no_grad()
def evaluate(data, split, ptypes=("jitter",)):
    decoder.eval(); fusion.eval(); rows = []
    for x in data:
        p = prompts[(x["zone"], x["tile"])]; cid = x["cid"].numpy()
        for ptype in ptypes:
            for s in range(0, len(p["ids"]), 64):
                with torch.autocast(**AMP):
                    logits, _, _ = forward(x, p[ptype][s:s + 64])
                masks = to_masks(logits).cpu().numpy()
                for k, m in enumerate(masks):
                    c = p["ids"][s + k]
                    rows.append(dict(tile=x["tile"], cid=c, prompt=ptype, **score(m, cid == c)))
    decoder.train(); fusion.train()
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ training
rng = np.random.default_rng(a.seed)
steps_per_epoch = sum(int(np.ceil(len(x["ids"]) / a.crowns_per_step)) for x in train)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps_per_epoch, pct_start=0.05)
best, hist = -1, []
for ep in range(1, a.epochs + 1):
    t1, tot, n = time.time(), 0.0, 0
    for ti in rng.permutation(len(train)):
        x = train[ti]; order = rng.permutation(len(x["ids"])); cid_gpu = x["cid"].to(DEV)
        for s in range(0, len(order), a.crowns_per_step):
            sel = order[s:s + a.crowns_per_step]
            boxes = jitter_boxes(x["tight"][sel], rng)                    # fresh sloppy boxes every time
            gt = torch.stack([(cid_gpu == x["ids"][k]).float() for k in sel])
            with torch.autocast(**AMP):
                logits, iou_pred, A = forward(x, boxes)
            loss, true_iou = seg_loss(logits, gt)
            loss = loss + F.mse_loss(iou_pred.float()[:, 0], true_iou.float())
            if a.aux > 0 and A is not None:
                loss = loss + a.aux * affinity_loss(A.float(), cid_gpu)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item(); n += 1
    v = evaluate(val, "val")
    rec = dict(epoch=ep, train_loss=tot / n, val_iou=v.iou.mean(), val_bf=v.bf.mean(), minutes=(time.time() - t1) / 60)
    hist.append(rec); pd.DataFrame(hist).to_csv(os.path.join(OUT, "train_log.csv"), index=False)
    flag = ""
    if rec["val_bf"] > best:
        best = rec["val_bf"]; flag = "  <- best so far, saved"
        torch.save(dict(decoder=decoder.state_dict(), fusion=fusion.state_dict(), args=vars(a), epoch=ep),
                   os.path.join(OUT, "best.pt"))
    log(f"epoch {ep:2d}/{a.epochs}: loss {rec['train_loss']:.3f} | val IoU {rec['val_iou']:.3f} "
        f"edge {rec['val_bf']:.3f} | {rec['minutes']:.1f} min{flag}")

# ------------------------------------------------------------------ final: best epoch on val + test (once)
ck = torch.load(os.path.join(OUT, "best.pt"), weights_only=False)
decoder.load_state_dict(ck["decoder"]); fusion.load_state_dict(ck["fusion"])
v = evaluate(val, "val", ("tight", "jitter")); v.to_csv(os.path.join(OUT, "val_per_crown.csv"), index=False)
te = evaluate(test, "test", ("tight", "jitter")); te.to_csv(os.path.join(OUT, "test_per_crown.csv"), index=False)
summ = pd.concat([v.assign(split="val"), te.assign(split="test")]).groupby(["split", "prompt"]).agg(
    crowns=("iou", "size"), mean_iou=("iou", "mean"), iou_ge_05=("iou", lambda s: (s >= .5).mean()),
    mean_bf=("bf", "mean"), median_area_err=("area_err", "median")).round(3)
summ.to_csv(os.path.join(OUT, "summary.csv"))
log(f"\nbest epoch {ck['epoch']} (chosen on validation)\n{summ.to_string()}")
if a.fusion == "attn": log(f"attention gate = {fusion.gate.item():.3f}")
log(f"\nDone in {(time.time() - t0) / 60:.1f} min -> {OUT}")
