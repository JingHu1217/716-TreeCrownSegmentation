# Set B: an image from a later date (Desmond)

This folder reproduces Section 5.3 and supplements S1-S3. Each slot below gives the exact command and the output file it writes.

**Conventions**
- Commands run from the data folder `TREECROWN_ROOT`, which contains `tiles/`, `features/`, `results/` and `sam2.1_b.pt`.
- `REPO` is this repository's folder:
  ```
  set TREECROWN_ROOT=D:/QuebecTrees      &  set REPO=C:/path/to/this/repo          (Windows)
  export TREECROWN_ROOT=/path/to/QuebecTrees; export REPO=/path/to/this/repo       (Linux/macOS)
  ```
- Every training command below was run for seeds 0, 1 and 2 (`--seed {0,1,2}` and run names ending `_s0`, `_s1`, `_s2`).
- Trained decoders are written to `results/<name>/` as `best.pt`, `summary.csv`, `train_log.csv` and the per-crown scores. Their logs are in `../results_paper/set_b/runs/`.
- The scripts that only summarise numbers (`report_set_b.py`, `transitions_set_b.py`) read the result files in `../results_paper/set_b/`, so they run without the data.

| File | What it does |
| --- | --- |
| `train_fusion.py`, `samcore.py`, `late_fusion.py` | Original box-prompt trainer with the fusion blocks, shared SAM helpers, and box-prompt late fusion (supplement S1). |
| `train_fusion_points.py` | Point-prompt trainer used for every set B decoder in the paper: one point per crown, otherwise `train_fusion.py` unchanged. It is the same file as `../pipeline/how_step4_was_built/point_prompt_trainer.py`; only the import path differs, so it runs from this folder. |
| `train_fusion_points_fine.py`, `how_built/make_fine_trainer.py` | Variant that combines the two dates on the 0.2 m feature map instead of the 0.8 m map (`--fine`; S3), and the script that generated it. |
| `automatic/auto_mode_two_dates.py` | Automatic mode with a one- or two-date decoder. It uses step 5's `paint`, `score_tile`, `pair_scores`, `summarise` and `size_prior`, taken unchanged from `../pipeline/step5_run_automatic_mode.py`, and fuses the two dates before decoding. It also runs the test-time controls (`--variants dup,other`) and late fusion (`L_late_s<k>`). It saves every outline map. |
| `automatic/rescore_pairs.py` | Scores the saved outline maps on the 5,935-pair list with step 5's scoring. Writes per-tile scores and one row per pair per run. |
| `automatic/report_set_b.py` | Second-date columns of Tables 2 and 4, the species split, crown-level precision / recall / F1, and the bootstrap intervals. |
| `automatic/transitions_set_b.py` | What happens to each pair when the second date is added: the outcome with the second date for each outcome with Sept 2 alone, and the recovery of fragmented vs under-covered pairs. |
| `data_prep/make_tiles_rasterio.py`, `data_prep/add_date.py` | Tiles without ArcGIS (same rules as `make_tiles.py`), and adding a third date (7 October: tiles, alignment, features). |
| `supplement/` | S1 (shared edge and spill with box and point prompts) and S3 (7 October, 0.2 m map) scoring and reports. |

## 1. Data
- **Tiles for 2 and 28 September:**
  - `python %REPO%/second_date/data_prep/make_tiles.py` (ArcGIS Pro), or without ArcGIS `python %REPO%/second_date/data_prep/make_tiles_rasterio.py %TREECROWN_ROOT%`.
  - Writes `tiles/z<z>/r<row>_c<col>.npz` and `tiles/tiles.csv`: 201 tiles (train 152 / validation 16 / test 33).
- **Features for each date:** `python %REPO%/second_date/data_prep/step3_cache_features.py %TREECROWN_ROOT%`. Writes `features/z<z>/<tile>_<date>.pt`.
- **7 October (S3):** `python %REPO%/second_date/data_prep/add_date.py %REPO% 2021-10-07 oct07`.
  - Writes the 7 October tiles and features, and `results/date_oct07/alignment.csv` (copy: `../results_paper/set_b/supplement/S3_oct07/alignment_oct07.csv`).
- **Alignment between dates:** `python %REPO%/second_date/data_prep/check_alignment.py <orthomosaic.tif> <crown polygons> <output folder>`. Median offsets are 3-5 cm (28 Sep); for 7 October, 4-7 cm, from `add_date.py` above.

## 2. Training (three seeds each)
Point prompts:

```
python %REPO%/second_date/train_fusion_points.py --root %TREECROWN_ROOT% --prompt point --name <name>_s<k> --seed <k> <options>
```

The decoders used in the paper, by name and options:

| Name | Options | Decoder |
| --- | --- | --- |
| `P_sept02` | `--fusion none` | one-date decoder, set B (2 September) |
| `P_sept28` | `--fusion none --main sept28` | 28 September alone |
| `P_taf` | `--fusion taf` | Temporal Affinity (2 + 28 September) |
| `P_taf_copy` | `--fusion taf --main sept02 --second sept02` | duplicate-date control (2 September in both inputs) |
| `P_avg`, `P_concat`, `P_diff`, `P_attn`, `P_taf_ms` | `--fusion avg`, `concat`, `diff`, `attn`, `taf_ms` | other blocks (join = `concat`, multi-scale = `taf_ms`) |
| `P_taf_aux` | `--fusion taf --aux 0.1` | Temporal Affinity + teaching loss |

- **Late fusion in automatic mode** needs no training. The run name `L_late_s<k>` in `auto_mode_two_dates.py` averages the per-point mask logits and predicted IoU of `P_sept02_s<k>` (on 2 September) and `P_sept28_s<k>` (on 28 September).
- **Box-prompt late fusion** (S1): `python %REPO%/second_date/late_fusion.py --root %TREECROWN_ROOT%` (run `L1_late`).

## 3. Automatic mode on the test tiles

```
python %REPO%/second_date/automatic/auto_mode_two_dates.py %REPO% --split test --grids 32,16 --variants normal,dup,other ^
    --runs P_sept02_s0,P_sept02_s1,P_sept02_s2,P_sept28_s0,P_sept28_s1,P_sept28_s2,P_taf_s0,P_taf_s1,P_taf_s2
python %REPO%/second_date/automatic/auto_mode_two_dates.py %REPO% --split test --grids 32,16 --variants normal ^
    --runs P_taf_copy_s0,...,P_avg_s0,...,P_concat_s0,...,P_diff_s0,...,P_attn_s0,...,P_taf_ms_s0,...,P_taf_aux_s0,...,L_late_s0,L_late_s1,L_late_s2
```

- The same commands with `--split val` give the validation numbers.
- **Settings:** step 5's fixed settings for a fine-tuned decoder: tau 0.5, stability 0.7, minimum area 0.25 x A_min (0.56 m2). `--grids 32,16` = points every 1.6 m and 0.8 m.
- **Outputs:**
  - outline maps in `results/auto_dates/outlines/<split>__<run>__<variant>__g<step>/`;
  - per-tile scores in `results/auto_dates/<split>__<run>__<variant>__g<step>.csv`.
- **Test-time controls** are set with `--variants`:
  - `dup` = the trained two-date decoder is given a copy of the main date as its second input (copy test);
  - `other` = it is given the second date of another tile, the next one in `tiles.csv` order.
- **Check:** a rerun of `P_taf_s0` with this script, now taking the scoring functions from `step5_run_automatic_mode.py`, gives per-tile scores identical to the saved ones.

## 4. Scoring on the 5,935-pair list

```
python %REPO%/second_date/automatic/rescore_pairs.py --split test        (and --split val)
```

- Scores every saved outline map with `tiles/touching_pairs.csv`, using step 5's `score_tile` and `pair_scores`. These follow the same rules as `../analysis/pair_evaluation_rules.py`: an own outline covers at least 50% of a crown, and a missed pair is either under-covered or fragmented.
- The script checks that its per-pair counts equal `pair_scores`' per-tile counts.
- It writes `results/auto_jing/<split>__<run>__<variant>__g<step>.csv` (per tile) and `results/auto_jing/pairs_<split>.csv.gz`. The latter has one row per pair per run: zone, tile, crown_a, crown_b, same_species, species, area of the smaller crown, run, seed, grid, variant, outcome, and grid points in each crown.
- Copies of both are in `../results_paper/set_b/` (`per_tile/` and `pairs_<split>.csv.gz`).

Then:

```
python %REPO%/second_date/automatic/report_set_b.py --split test          -> ../results_paper/set_b/paper_auto_test.txt (also --split val)
python %REPO%/second_date/automatic/transitions_set_b.py                  -> ../results_paper/set_b/transitions_set_b.txt
```

Where each number in the paper comes from. Mean ± std over seeds 0-2; intervals are 95% ranges from resampling the test tiles.

| Paper | File, line |
| --- | --- |
| Table 2, second-date columns; the species split (separated for different / same species, merged same-species) | `paper_auto_test.txt`, tables for 1.6 m and 0.8 m |
| Table 4, second-date columns; Fig. 5 (date bars) | `transitions_set_b.txt`, "Outcome with the second date (%) by outcome with Sept 2 alone" |
| Separation gain over one date: +3.5 (2.3-4.9) at 1.6 m, +2.2 (1.2-3.2) at 0.8 m | `paper_auto_test.txt`: "Sept 2 + Sept 28 (Temporal Affinity) minus Sept 2 alone" |
| Gain beyond the duplicate-date control: +2.1 (0.9-3.5), +1.8 (0.7-3.0); extra parameters alone +1.4 / +0.4 | "... minus Temporal Affinity TRAINED on Sept 2 twice"; "Temporal Affinity TRAINED on Sept 2 twice minus Sept 2 alone" |
| F1 difference | same lines, F1 column |
| Temporal Affinity minus join: +1.2 (0.3-2.1) at 1.6 m; +0.5 (-0.2 to 1.3) at 0.8 m | "Join minus Sept 2 + Sept 28 (Temporal Affinity)" (sign reversed) |
| Copy test and another tile's second date | "... minus copy test", "... minus another tile's Sept 28" |
| Set B precision, recall and F1 with their SDs (e.g. precision 0.727 (0.013) at 1.6 m) | `paper_auto_test.txt`, block "Crown-level precision / recall / F1" |
| Fragmented vs under-covered recovery: 44.3% vs 34.9%, difference 9.3 points (3.0-15.2) | `transitions_set_b.txt`, 1.6 m: fragmented_separated, undercovered_separated, fragmented_minus_undercovered |
| Fig. 8 values | `paper_auto_test.txt` (separated, merged, missed per model and control) |

## 5. Supplement
- **S1, box and point prompts (shared edge, spill).** The trained decoders are scored on the test (and validation) tiles with the fixed prompts:
  ```
  python %REPO%/second_date/supplement/boundary_scoring.py %REPO% --splits test,val                                (box decoders)
  python %REPO%/second_date/supplement/boundary_scoring.py %REPO% --points --only_runs --splits test,val --runs P_sept02_s0,...,P_taf_s2
  python %REPO%/second_date/supplement/boundary_report.py --split test        python %REPO%/second_date/supplement/seeds_report.py test
  python %REPO%/second_date/supplement/points_boundary_report.py test         python %REPO%/second_date/supplement/points_report.py
  ```
  - Box decoders are trained with `python %REPO%/second_date/train_fusion.py --root %TREECROWN_ROOT% --name <name> --fusion <block> --seed <k>`. The runs are `B1_sept02` (`--fusion none`), `F2_avg`, `F3_concat`, `F4_diff`, `F5_attn`, `F6_taf`, `F6b_taf_aux` (`--fusion taf --aux 0.1`) and `F7_taf_ms`.
  - Table S1: `../results_paper/set_b/supplement/S1_box_prompts/` and `S1_point_prompts/`.
- **S2, fusion blocks in automatic mode.** Table S2 comes from `../results_paper/set_b/paper_auto_test.txt`: the rows for every block, and the lines "<block> minus Sept 2 alone" and "<block> minus Sept 2 + Sept 28 (Temporal Affinity)". Validation: `paper_auto_val.txt`.
- **S3, 7 October and the 0.2 m feature map (validation tiles).**
  - 7 October decoders: the training commands of section 2 with `--second oct07`:
    - `P07_taf_s{0,1,2}` (`--fusion taf`); `P07_attn_s0`, `P07_taf_ms_s0`;
    - `P_oct07_s0` (`--fusion none --main oct07`);
    - box decoders `B07_attn_s0`, `B07_taf_s0` with `train_fusion.py --second oct07`.
  - 7 October scoring:
    ```
    python %REPO%/second_date/supplement/boundary_scoring.py %REPO% --points --only_runs --splits val --runs P_sept02_s0,P_oct07_s0,P07_taf_s0,P07_attn_s0,P07_taf_ms_s0,P07_taf_s1,P07_taf_s2
    python %REPO%/second_date/supplement/boundary_scoring.py %REPO% --only_runs --splits val --runs B07_attn_s0,B07_taf_s0
    python %REPO%/second_date/supplement/gate_oct07_report.py          python %REPO%/second_date/supplement/gate_oct07_seeds.py
    ```
  - Automatic mode with 7 October: section 3 with `--split val --runs P07_taf_s0,P07_taf_s1,P07_taf_s2 --variants normal,dup,other`. The rows "Sept 2 + Oct 7" are in `paper_auto_val.txt`.
  - 0.2 m feature map: `python %REPO%/second_date/train_fusion_points_fine.py --root %TREECROWN_ROOT% --prompt point --fine --name PF_<block>_s<k> --fusion <block> --seed <k>`, for the blocks taf, attn, concat, diff, avg and taf + `--aux 0.1`. Then `python %REPO%/second_date/supplement/points_fine_report.py`.
  - Results: `../results_paper/set_b/supplement/S3_oct07/` and `S3_fine_grid/`.

## 6. Result files (`../results_paper/set_b/`)
- `paper_auto_test.txt`, `paper_auto_val.txt` - all automatic-mode numbers above.
- `table_set_b_test.csv` - the test table as one CSV: separated, merged, missed and F1 per model.
- `transitions_set_b.txt` - pair transitions when the second date is added.
- `pairs_test.csv.gz`, `pairs_val.csv.gz` - outcome of every touching pair in every run.
- `per_tile/` - per-tile crown and pair counts for every run.
- `runs/<name>/` - `summary.csv` and `run_log.txt` of every trained decoder.
- `supplement/` - S1 and S3 tables.
