# Point prompts instead of boxes

Added by Desmond (2026-11-18). Nothing in `code/` is changed.

## Why

With a box prompt the model is already told which tree to outline and roughly where it ends, and all fusion methods
score within about 0.005 of the Sept 2 model. A single point says much less, so the second date has more room to help.
We train and score every method again with one point per crown and compare with the box results.

## Files

| File | What it is |
| --- | --- |
| `tool/make_point_trainer.py` | Builds `train_fusion_points.py` from `code/train_fusion.py` by a fixed list of text replacements. Each replacement is checked to match exactly once, so if `train_fusion.py` changes the build stops instead of silently drifting. |
| `tool/train_fusion_points.py` | The built trainer. Same model, loss, schedule, data split and selection rule as `code/train_fusion.py`; the only addition is `--prompt point` (default) or `--prompt box`. Do not edit it by hand; edit the generator and rebuild. |
| `tool/eval_points.csv` | The fixed points used for scoring, one row per whole crown in the validation and test tiles (937 + 4,058 crowns). Pixel coordinates inside the 1024 × 1024 tile. |

## The point rule

- **Inner part of a crown:** pixels whose distance to the crown's edge is at least half that of the deepest pixel
  (distance transform of the hand-drawn outline).
- **Training:** one random pixel from the inner part, drawn again at every step. This is the counterpart of the
  randomly shifted boxes.
- **Scoring:** fixed points, the same for every method.
  - `centre`: the pixel farthest from the crown's edge. This is the main one, and it picks the best epoch on validation.
  - `jitter`: one random pixel from the inner part, drawn once with seed 0.
- **Output:** a single mask per point, the same decoder path as the box runs (`multimask_output=False`).
- The point is passed to SAM's prompt encoder as one positive click (label 1).

The trainer writes the fixed points to `data/features/eval_points.pt` the first time it runs. `eval_points.csv` is the
same content in readable form, made from Desmond's rebuilt tiles. If you rebuild the points on your own tiles, a few
may differ by a pixel.

## How to run

From the repo folder, in the same Python environment as the other parts:

```
python tool\make_point_trainer.py                                   (only needed if code\train_fusion.py changed)
python tool\train_fusion_points.py --name P_sept02_s0  --fusion none --seed 0
python tool\train_fusion_points.py --name P_sept28_s0  --fusion none --main sept28 --seed 0
python tool\train_fusion_points.py --name P_avg_s0     --fusion avg --seed 0
python tool\train_fusion_points.py --name P_concat_s0  --fusion concat --seed 0
python tool\train_fusion_points.py --name P_diff_s0    --fusion diff --seed 0
python tool\train_fusion_points.py --name P_taf_s0     --fusion taf --seed 0
python tool\train_fusion_points.py --name P_attn_s0    --fusion attn --seed 0
python tool\train_fusion_points.py --name P_taf_aux_s0 --fusion taf --aux 0.1 --seed 0
python tool\train_fusion_points.py --name P_taf_ms_s0  --fusion taf_ms --seed 0
```

Each run takes about 18 minutes on an RTX 5080 laptop and writes `data\results\<name>\` in the same format as the box
runs. The summary has rows for `centre` and `jitter` instead of `tight` and `jitter`.

## Checks done

- `--prompt box` on a small run (6 training tiles, 1 epoch) gives nearly the same numbers as `code/train_fusion.py`:
  training loss 0.204 against 0.209, validation IoU 0.736 and edge score 0.531 in both. It is not bit-identical.
- A point run on the same small set trains and scores end to end.

## Status

All nine models were trained with seeds 0, 1 and 2. Results: `results_des/` (start with its README.md).
