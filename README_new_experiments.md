# New experiments (Jing, Nov 2026)

This adds three things on top of the original setup: **Experiment 3** (two dates fused on SAM's fine grids, box prompt), **Experiment 4** (fine grids, point prompt), and **automatic mode** (SAM clicks the image by itself; no prompt from us). Everything uses the same `data` folder, tiles, split and settings as before.

## Files

| File | What it does |
| --- | --- |
| `tool/make_point_trainer.py` | Builds `tool/train_fusion_points.py` (point-prompt trainer) from `tool/base/code/train_fusion.py` (the original) |
| `tool/make_fine_trainer.py` | Builds `tool/train_fusion_points_fine.py`: adds fusion on the 0.2 m and 0.4 m grids (`avg_fine`, `concat_fine`, `diff_fine`, `taf_fine`, `attn_fine`; `--aux` = TAF + teaching loss). The 0.8 m grid stays Sept 2 only |
| `tool/make_eval_points.py`, `tool/eval_points.csv` | Fixed test clicks: "centre" (deepest point of each crown) and "jitter" (random inner point) |
| `tool/auto_cues.py` | Automatic mode: grid clicks every 1.6 m, keeps the best outlines, then optional photo cues (treetops, dark gaps, shape, size) to split merged crowns. Scores touching pairs: separated / merged / missed |
| `tool/oracle_split.py` | Checks the best gain a perfect "should we split this outline?" model could give |
| `EXP3_FINE_BOX.bat` | Experiment 3 runs (seed 0) |
| `EXP4_REFERENCE.bat`, `EXP4_FINE_POINT.bat` | Experiment 4: Sept 2-only point model, then the fusion runs |
| `TRAIN_SEPT2_POINT_MODEL.bat` | Trains only the Sept 2 point model (`P_sept02_s0`), needed by automatic mode |
| `QUICK_CHECK_AUTO_CUES.bat` | Automatic mode on the 16 validation tiles (quick check) |
| `RUN_AUTO_CUES.bat` | Full automatic-mode runs: tune on validation, test once |
| `results/` | Result tables (below) |

How to run (from the repo folder, `data` in place): double-click the `.bat`. Finished runs are skipped if you rerun. `oracle_split.py` needs the outlines from `QUICK_CHECK_AUTO_CUES.bat`; run it from the `code` folder with `python ..\tool\oracle_split.py`.

## Results

### Experiment 3: fine grids + box (test, random box; seed 0)

| Run | IoU | Edge score |
| --- | --- | --- |
| Sept 2 only | 0.798 | 0.709 |
| average | 0.796 | 0.703 |
| join (concat) | 0.800 | 0.713 |
| difference | 0.799 | 0.711 |
| TAF | 0.800 | 0.713 |
| TAF + teaching | 0.800 | 0.713 |
| attention | 0.798 | 0.710 |

Best gain is +0.004 edge score. That is real but small.

### Experiment 4: fine grids + point (test, random inner point)

| Run | IoU | Edge score |
| --- | --- | --- |
| Sept 2 only | 0.685 | 0.572 |
| average (seed 0 / 1) | 0.684 / 0.685 | 0.569 / 0.570 |
| join (seed 0 / 1) | 0.686 / 0.687 | 0.575 / 0.577 |
| difference | 0.683 | 0.571 |
| TAF | 0.685 | 0.573 |
| TAF + teaching | 0.686 | 0.575 |
| attention | 0.684 | 0.571 |

No real gain. The point-prompt gain from Desmond's 0.8 m TAF does not carry over to the fine grids.

### Automatic mode (validation, 934 crowns, 1,536 touching pairs)

| Run | Clicks | Model | Cues | Pairs separated | Merged |
| --- | --- | --- | --- | --- | --- |
| R0 | grid | plain SAM | none | 20% | 65% |
| R0f | grid | our Sept 2 point model | none | **71.5%** | **9.4%** |
| R3 | grid | ours | all cues | 41% | - |
| R5 | treetops | ours | all cues | 18% | - |
| R6 | grid | ours | cues, only on suspicious outlines | 67.6% | 7.6% |
| R7 | grid | ours | shape + size, only on suspicious outlines | 71.6% | 9.3% |

R0f by species: different species 79.7% separated / 1.6% merged; same species 62.8% / 17.7%. The grid with our fine-tuned model works best, and fine-tuning matters a lot (20% → 71.5%). Photo cues don't help.

**Split check (`oracle_split.py`):** even a perfect split decision only reaches 71.9–72.5% separated (+0.4 to +1.0 points), so a learned split model is not worth building. Most remaining errors are outlines that are too small or off-centre (cover only 30–50% of the tree), plus same-species merging.

Files: `results/exp3_fine_box/`, `results/exp4_fine_point/` (summary per run: IoU, edge score `mean_bf`, for test and validation), `results/auto_mode/` (`pilot_summary.csv`, `oracle_summary.csv`, per-tile scores, log).
