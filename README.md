# TreeCrown-Fusion

Does a second drone photo (a different date) help outline individual tree crowns, and which way of combining the two photos works best?
We fine-tune **SAM 2.1** (its mask head) on the [Quebec Trees](https://zenodo.org/records/8148479) dataset (Sept 2 + Sept 28, 2021) and compare ways of fusing the two dates, including our new **Temporal Affinity** module.

## Quick start (Windows laptop with an NVIDIA GPU)

1. **Get the code:** `git clone <this repo>` (or GitHub Desktop: *Clone repository*).
2. **Get the data:** copy the shared `data` folder (about 4 GB, from OneDrive/USB) **into this folder**, so you have `TreeCrown-Fusion\data\features`, `data\tiles`, `data\results`.
3. **Set up Python (one time):** double-click `SETUP.bat`. It must end with **READY**.
   No Anaconda/Miniforge yet? Install [Miniforge](https://conda-forge.org/download/) first, then run `SETUP.bat` again.
4. **Run your part** (about 4 hours, keep the laptop plugged in):
   - Jing: `PART_A_JING.bat`
   - Groupmate: `PART_B_GROUPMATE.bat`
   If it stops, run it again: finished runs are skipped.
5. **Share results:** zip `data\results` and send it back.

The SAM weights (`sam2.1_b.pt`) download automatically on first run.

## What each part runs

| Part | Runs |
| --- | --- |
| A (Jing) | `F2_avg` average · `F3_concat` join · `F4_diff` difference · `F6_taf` Temporal Affinity |
| B (groupmate) | `L1_late` late fusion · `F5_attn` attention · `F6b_taf_aux` Temporal Affinity + extra teaching · `F7_taf_ms` multi-scale Temporal Affinity |

Already done: `baseline0` (plain SAM), `B1_sept02` (fine-tuned head, Sept 2 only: test IoU 0.798, edge score 0.709), `B1_sept28` (fine-tuned head, Sept 28 only: test IoU 0.732, edge score 0.533).
The two trained heads are in the `weights` folder of this repo.

## Files

| File | What it does |
| --- | --- |
| `weights/` | The trained SAM heads for Sept 2 and Sept 28 |
| `code/samcore.py` | SAM 2.1 helpers: encoder, prompt + mask decoder, scoring |
| `code/train_fusion.py` | Trains the mask head + one fusion method; picks the best round on validation; scores the test zone once |
| `code/late_fusion.py` | Averages the Sept 2 and Sept 28 models' outlines |
| `tools/step3_cache_features.py` | How the saved SAM features in `data/features` were made (record only; you don't run it) |
| `tools/make_tiles.py` | How the tiles were cut (ArcGIS Pro Python; record only) |

## Fair-comparison rules

Same code, same settings, same seed (0), same data and boxes for everyone. **Do not edit the code or settings.** Train on zones 1-2, choose on validation, test zone 3 only at the end (the script does this).

## Data split

| Group | Where | Tiles | Crowns |
| --- | --- | --- | --- |
| Train | zones 1-2 | 147 | 14,424 |
| Validation | blocks inside zones 1-2 | 15 | 937 |
| Test | zone 3 | 33 | 4,058 |
