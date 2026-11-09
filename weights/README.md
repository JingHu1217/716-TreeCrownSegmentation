# Trained SAM mask heads (about 17 MB each)

| File | Trained on | Test score (zone 3, jittered boxes) |
| --- | --- | --- |
| `sam_head_sept02.pt` | Sept 2 photos only | IoU 0.798, edge score 0.709 |
| `sam_head_sept28.pt` | Sept 28 photos only | IoU 0.732, edge score 0.533 |

Only the mask decoder ("head", ~4.2 M numbers) is inside. The SAM image encoder is unchanged, so use these with the normal `sam2.1_b.pt`.
Load: `ck = torch.load(path, weights_only=False); decoder.load_state_dict(ck["decoder"])` (see `code/late_fusion.py`).
