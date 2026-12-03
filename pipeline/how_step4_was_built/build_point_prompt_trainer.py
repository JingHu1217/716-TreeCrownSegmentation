"""Builds tool\\train_fusion_points.py from code\\train_fusion.py by a fixed list of text replacements,
so everything not listed here (model, loss, schedule, data split, selection rule) is her code unchanged. Ember, 2026-11-18.

Added: --prompt point|box (default point).  With --prompt box the script behaves like her original.
Point rule
  training : one random pixel from the crown's inner part (at least half as far from the edge as its deepest pixel), new each step
  scoring  : fixed points in features\\eval_points.pt (built once): "centre" = the pixel farthest from the crown's edge (primary,
             used to pick the best epoch), "jitter" = one random inner-part pixel drawn with seed 0
  output   : single mask (same decoder path as the box runs)
Usage: python tool\\make_point_trainer.py        (run from the repo folder)
"""
import io, os, sys
repo = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
s = io.open(os.path.join(repo, "code", "train_fusion.py"), encoding="utf-8").read()

def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)

rep('from samcore import load_sam, decode, to_masks, score, tile_crowns, jitter_boxes',
    'import cv2\nsys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))\n'
    'from samcore import load_sam, decode, to_masks, score, tile_crowns, jitter_boxes')
rep('ap.add_argument("--seed", type=int, default=0);',
    'ap.add_argument("--prompt", default="point", choices=["point", "box"])\nap.add_argument("--seed", type=int, default=0);')
rep('prompts = torch.load(os.path.join(FEAT, "eval_prompts.pt"), weights_only=False)\n',
    '''prompts = torch.load(os.path.join(FEAT, "eval_prompts.pt"), weights_only=False)
POINT = a.prompt == "point"
SEL, FINAL = ("centre", ("centre", "jitter")) if POINT else ("jitter", ("tight", "jitter"))

def inner_pixels(m):
    """Centre (pixel farthest from the edge, xy) and the crown's inner part (distance to edge >= half the maximum), xy pixels."""
    ys, xs = np.nonzero(m); y0, x0 = ys.min(), xs.min()
    d = cv2.distanceTransform(np.pad(m[y0:ys.max() + 1, x0:xs.max() + 1], 1).astype(np.uint8), cv2.DIST_L2, 5)
    cy, cx = np.unravel_index(d.argmax(), d.shape); iy, ix = np.nonzero(d >= 0.5 * d.max())
    return np.array([cx - 1 + x0 + 0.5, cy - 1 + y0 + 0.5], np.float32), np.stack([ix - 1 + x0, iy - 1 + y0], 1).astype(np.int16)

PTS_FILE = os.path.join(FEAT, "eval_points.pt")
if POINT and not os.path.exists(PTS_FILE):
    rng0, pts = np.random.default_rng(0), {}
    for t in tiles[tiles.split.isin(["val", "test"])].itertuples():
        if (t.zone, t.tile) not in prompts: continue
        cid0 = np.load(os.path.join(TILES, f"z{t.zone}", t.tile + ".npz"))["crown_id"]; ids0 = prompts[(t.zone, t.tile)]["ids"]
        both = [inner_pixels(cid0 == c) for c in ids0]
        pts[(t.zone, t.tile)] = dict(ids=ids0, centre=np.array([b[0] for b in both], np.float32).reshape(-1, 2),
                                     jitter=np.array([b[1][rng0.integers(len(b[1]))] + 0.5 for b in both], np.float32).reshape(-1, 2))
    torch.save(pts, PTS_FILE)
points = torch.load(PTS_FILE, weights_only=False) if POINT else None
''')
rep('tight=tight, feats=feats))', 'tight=tight, feats=feats,\n                         inner=[inner_pixels(cid == c)[1] for c in ids] if POINT and split == "train" else None))')
rep('def forward(x, boxes):',
    '''def decode_prompt(embed, hr0, hr1, prm):
    if not POINT: return decode(sam, embed, hr0, hr1, prm, decoder=decoder)
    p = torch.as_tensor(prm, dtype=torch.float32, device=embed.device).view(-1, 1, 2)
    lab = torch.ones((p.shape[0], 1), dtype=torch.int32, device=embed.device)
    sparse, dense = sam.sam_prompt_encoder(points=(p, lab), boxes=None, masks=None)
    logits, iou, _, _ = decoder(image_embeddings=embed[None].float(), image_pe=sam.sam_prompt_encoder.get_dense_pe(),
                                sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                multimask_output=False, repeat_image=p.shape[0] > 1,
                                high_res_features=[hr0[None].float(), hr1[None].float()])
    return logits, iou

def forward(x, boxes):''')
rep('logits, iou = decode(sam, emb[0], hr0, hr1, boxes, decoder=decoder)', 'logits, iou = decode_prompt(emb[0], hr0, hr1, boxes)')
rep('def evaluate(data, split, ptypes=("jitter",)):', 'def evaluate(data, split, ptypes=(SEL,)):')
rep('p = prompts[(x["zone"], x["tile"])]; cid = x["cid"].numpy()', 'p = (points if POINT else prompts)[(x["zone"], x["tile"])]; cid = x["cid"].numpy()')
rep('boxes = jitter_boxes(x["tight"][sel], rng)                    # fresh sloppy boxes every time',
    'boxes = (np.stack([x["inner"][k][rng.integers(len(x["inner"][k]))] for k in sel]).astype(np.float32) + 0.5 if POINT\n'
    '                     else jitter_boxes(x["tight"][sel], rng))          # fresh random inner point (or sloppy box) every time')
rep('v = evaluate(val, "val", ("tight", "jitter"))', 'v = evaluate(val, "val", FINAL)')
rep('te = evaluate(test, "test", ("tight", "jitter"))', 'te = evaluate(test, "test", FINAL)')
rep('log(f"run {a.name}: fusion={a.fusion} dates={dates} device={DEV}")', 'log(f"run {a.name}: fusion={a.fusion} dates={dates} device={DEV} prompt={a.prompt}")')
head = ('# GENERATED by tool\\make_point_trainer.py from code\\train_fusion.py (Jing Hu). Do not edit by hand; edit the generator.\n'
        '# Only change: --prompt point|box. See make_point_trainer.py for the point rule.\n')
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_fusion_points.py")
io.open(out, "w", encoding="utf-8", newline="\n").write(head + s)
print("wrote", out)
