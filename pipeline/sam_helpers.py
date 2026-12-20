# Shared helpers: load SAM 2.1, encode tiles, decode masks, scoring.
# (Code for "Temporal Affinity: Adding a Temporal Dimension to the Segment Anything Model for Tree Crown Delineation"; commands in README.md, Set A)
"""Shared SAM 2.1 helpers for the tree-crown fusion study.

encode():  frozen SAM image encoder -> {"embed": 256x64x64, "hr0": 32x256x256, "hr1": 64x128x128}
decode():  prompt encoder + mask decoder on (possibly fused) features + boxes -> low-res logits (N,1,256,256), IoU scores
Mirrors ultralytics' SAM2Predictor (get_im_features / _inference_features) so results match plain SAM exactly.
"""
import numpy as np, torch, torch.nn.functional as F, cv2
from ultralytics import SAM

MEAN = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
STD = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
SIZES = [(256, 256), (128, 128), (64, 64)]          # stride 4, 8, 16 for a 1024 x 1024 input


def load_sam(weights="sam2.1_b.pt", device="cuda"):
    m = SAM(weights).model.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@torch.no_grad()
def encode(model, img_rgb, device="cuda"):
    """img_rgb: HxWx3 uint8 RGB, 1024x1024. Returns half-precision CPU tensors."""
    x = torch.from_numpy(np.ascontiguousarray(img_rgb)).permute(2, 0, 1)[None].float().to(device)
    x = (x - MEAN.to(device)) / STD.to(device)
    backbone_out = model.forward_image(x)                       # applies decoder.conv_s0/conv_s1 to high-res levels
    _, vision_feats, _, _ = model._prepare_backbone_features(backbone_out)
    if model.directly_add_no_mem_embed:
        vision_feats[-1] = vision_feats[-1] + model.no_mem_embed
    f = [v.permute(1, 2, 0).reshape(1, -1, *s) for v, s in zip(vision_feats, SIZES)]
    return {"hr0": f[0][0].half().cpu(), "hr1": f[1][0].half().cpu(), "embed": f[2][0].half().cpu()}


def decode(model, embed, hr0, hr1, boxes, decoder=None):
    """embed: (256,64,64) tensor on device (float); hr0/hr1 high-res feats; boxes: (N,4) xyxy pixels (1024 space).
    decoder: optional trainable copy of model.sam_mask_decoder. Returns logits (N,1,256,256), iou_pred (N,1)."""
    dev = embed.device
    dec = decoder if decoder is not None else model.sam_mask_decoder
    b = torch.as_tensor(boxes, dtype=torch.float32, device=dev).view(-1, 2, 2)
    lab = torch.tensor([[2, 3]], dtype=torch.int32, device=dev).expand(b.shape[0], -1)
    sparse, dense = model.sam_prompt_encoder(points=(b, lab), boxes=None, masks=None)
    logits, iou, _, _ = dec(image_embeddings=embed[None].float(),
                            image_pe=model.sam_prompt_encoder.get_dense_pe(),
                            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                            multimask_output=False, repeat_image=b.shape[0] > 1,
                            high_res_features=[hr0[None].float(), hr1[None].float()])
    return logits, iou


def to_masks(logits, size=1024):
    """Low-res logits -> full-size boolean masks (bilinear upsample, threshold 0, as SAM does)."""
    return F.interpolate(logits.float(), size=(size, size), mode="bilinear", align_corners=False)[:, 0] > 0


# ---------- scoring ----------
def _boundary(m):
    m = m.astype(np.uint8)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0


def bf_score(pred, gt, tol=2):
    bp, bg = _boundary(pred), _boundary(gt)
    if bp.sum() == 0 or bg.sum() == 0:
        return 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    prec = (bp & cv2.dilate(bg.astype(np.uint8), k).astype(bool)).sum() / bp.sum()
    rec = (bg & cv2.dilate(bp.astype(np.uint8), k).astype(bool)).sum() / bg.sum()
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def score(pred, gt):
    inter, union = (pred & gt).sum(), (pred | gt).sum()
    return dict(iou=inter / max(union, 1), bf=bf_score(pred, gt), area_err=(pred.sum() - gt.sum()) / gt.sum())


# ---------- prompts (identical to baseline 0) ----------
def tile_crowns(cid_map):
    """Crowns fully inside the tile, their masks and tight boxes, in baseline-0 order."""
    border = np.unique(np.concatenate([cid_map[0], cid_map[-1], cid_map[:, 0], cid_map[:, -1]]))
    ids = [int(c) for c in np.unique(cid_map[cid_map > 0]) if c not in border]
    gts, tight = [], []
    for c in ids:
        m = cid_map == c; ys, xs = np.nonzero(m)
        gts.append(m); tight.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    return ids, gts, np.array(tight, float).reshape(-1, 4)


def jitter_boxes(tight, rng, frac=0.10, size=1024):
    w, h = tight[:, 2] - tight[:, 0], tight[:, 3] - tight[:, 1]
    j = tight + rng.uniform(-frac, frac, tight.shape) * np.stack([w, h, w, h], 1)
    j[:, [0, 2]] = j[:, [0, 2]].clip(0, size); j[:, [1, 3]] = j[:, [1, 3]].clip(0, size)
    return j
