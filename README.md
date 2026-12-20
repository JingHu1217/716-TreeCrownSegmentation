# Temporal Affinity: Adding a Temporal Dimension to the Segment Anything Model for Tree Crown Delineation

Code, results and supplementary material for the paper *"Temporal Affinity: Adding a Temporal Dimension to the Segment Anything Model for Tree Crown Delineation"*, submitted to SSTD 2027.
Jing Hu and Desmond Wang (Center for Geospatial Analytics) and Ranga Raju Vatsavai (Department of Computer Science), North Carolina State University.

We add a second acquisition date to SAM 2.1's automatic mode with Temporal Affinity (TAF), a lightweight fusion block that compares how each location and its neighbors changed between 2 and 28 September 2021. On 33 held-out drone tiles (Quebec Trees dataset) we follow 5,935 pairs of touching reference crowns through two changes, the second date with TAF and a denser point grid (1.6 m to 0.8 m), and measure which errors each change recovers and which persist.

## Folder layout

| Folder | Contents |
| --- | --- |
| `pipeline/` | Steps 1-5: tiles, SAM 2.1 features, fixed test points, decoder fine-tuning, automatic mode with scoring |
| `second_date/` | Second-date tiles and features, alignment check, fusion blocks (Temporal Affinity and the others), late fusion, box/point evaluation |
| `analysis/` | Pair-level evaluation, tables, bootstrap intervals and rule checks |
| `figures/` | TikZ/pgfplots sources of every figure and the scripts that make the image panels |
| `data_tables/` | `tiles.csv`, `crowns.csv`, `touching_pairs.csv` |
| `results_paper/` | Tables written by `analysis/`, so results can be checked without rerunning |
| `supplementary/` | Supplementary material cited in the paper (Sections S1-S4, Figures S1-S5, Tables S1-S4): LaTeX source, figures and PDF |
| `paper/` | LaTeX source and compiled PDF of the paper |

## Setup

1. Install PyTorch (GPU build), then `pip install -r requirements.txt`. SAM 2.1 (`sam2.1_b.pt`) is downloaded by Ultralytics on first use; it is not in this repository (162 MB).
2. Download the Quebec Trees dataset (Cloutier, Germain and Laliberté, 2023; Zenodo, doi:10.5281/zenodo.8148479): the 2 September and 28 September 2021 orthomosaics and the crown polygons (7 October for supplement S3). The data are not included here.
3. Set the environment variable `TREECROWN_ROOT` to your data folder (it will contain `tiles/` and `results/`). Copy the three CSV files from `data_tables/` into `TREECROWN_ROOT/tiles/`.

touching_pairs.csv lists the pairs of reference crowns whose polygons touch (a 0.15 m buffer around each polygon; 85% of the pairs are also adjacent in the 5 cm raster, analysis/06_rule_checks.py). pipeline/step0_make_reference_tables.py rebuilds crowns.csv and touching_pairs.csv from the crown polygons and gives the same tables.

## Set A: denser point prompts - `pipeline/`

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `step1_make_tiles.py` | 51.2 m tiles at 5 cm (1024 x 1024 px) and crown-ID rasters, 2 September |
| 2 | `step2_save_sam_features.py` | Frozen SAM 2.1 encoder (Hiera base-plus), features stored once per tile |
| 3 | `step3_make_fixed_test_points.py` | Fixed point prompts for validation scoring |
| 4 | `step4_finetune_mask_decoder.py` | Fine-tunes the mask decoder: one point per crown, loss 20 focal + Dice + (predicted IoU - IoU)^2, AdamW 1e-4, 15 epochs, seeds 0-2 |
| 5 | `step5_run_automatic_mode.py` | Automatic mode: grid every 32 px (1.6 m) or 16 px (0.8 m), one mask per point, filter (predicted IoU >= 0.5, stability >= 0.7, area >= 0.56 m2), combine (best predicted IoU first, accept if >= 50% of pixels still free); crown-level and pair-level scores. Also runs two-date decoders. |

### Commands (set A)

Run from the repository folder, with `TREECROWN_ROOT` set (see Setup). Steps 2, 4 and 5 need a GPU. Commands are shown for the Windows command prompt; on Linux or macOS write `$TREECROWN_ROOT` instead of `%TREECROWN_ROOT%`.

```
:: Check that PyTorch, the GPU and SAM 2.1 are installed
python pipeline/check_environment.py

:: Step 0 - reference tables from the crown polygons (writes %TREECROWN_ROOT%/tiles/crowns.csv and touching_pairs.csv;
::   reproduces data_tables/ exactly: 22,933 crowns, 41,849 touching pairs). Needs the shapefiles in
::   %TREECROWN_ROOT%/extracted/labels/shapefile/Z<zone>_polygons.shp
python pipeline/step0_make_reference_tables.py

:: Step 1 - tiles and crown-ID rasters. Needs ArcGIS Pro's Python (arcpy). First edit the two paths at the top of the script:
::   ROOT = the unzipped dataset (rgb/<date>-sbl-z<zone>-rgb-cog.tif, labels/shapefile/Z<zone>_polygons.shp), OUT = %TREECROWN_ROOT%/tiles
"C:/Program Files/ArcGIS/Pro/bin/Python/envs/arcgispro-py3/python.exe" pipeline/step1_make_tiles.py
::   Without ArcGIS: python second_date/data_prep/make_tiles_rasterio.py   (same rules; reads %TREECROWN_ROOT%/raw)

:: Step 2 - SAM 2.1 image features of every tile and date (writes features/ and features/eval_prompts.pt)
python pipeline/step2_save_sam_features.py %TREECROWN_ROOT%

:: Step 3 - fixed point prompts for scoring (features/eval_points.pt)
python pipeline/step3_make_fixed_test_points.py

:: Step 4 - fine-tune the mask decoder, three seeds (about 75 min each) -> results/P_sept02_s<seed>/best.pt
python pipeline/step4_finetune_mask_decoder.py --name P_sept02_s0 --fusion none --prompt point --seed 0
python pipeline/step4_finetune_mask_decoder.py --name P_sept02_s1 --fusion none --prompt point --seed 1
python pipeline/step4_finetune_mask_decoder.py --name P_sept02_s2 --fusion none --prompt point --seed 2

:: Step 5 - automatic mode on the 33 test tiles, one command per run in the paper
::   writes results/auto_cues/pilot_summary<label>.csv and the predicted crowns in results/auto_cues/pilot_outlines/
python pipeline/step5_run_automatic_mode.py --pilot --split test --runs R0 --label _plain_test
python pipeline/step5_run_automatic_mode.py --pilot --split test --runs R0f --grid_step 32 --label _test
python pipeline/step5_run_automatic_mode.py --pilot --split test --runs R0f --grid_step 16 --label _dense_test
python pipeline/step5_run_automatic_mode.py --pilot --split test --runs R0f --grid_step 32 --label _s1_test       --head %TREECROWN_ROOT%/results/P_sept02_s1/best.pt
python pipeline/step5_run_automatic_mode.py --pilot --split test --runs R0f --grid_step 16 --label _s1_dense_test --head %TREECROWN_ROOT%/results/P_sept02_s1/best.pt
python pipeline/step5_run_automatic_mode.py --pilot --split test --runs R0f --grid_step 32 --label _s2_test       --head %TREECROWN_ROOT%/results/P_sept02_s2/best.pt
python pipeline/step5_run_automatic_mode.py --pilot --split test --runs R0f --grid_step 16 --label _s2_dense_test --head %TREECROWN_ROOT%/results/P_sept02_s2/best.pt
```

`--pilot` uses fixed settings and scores each run once, with no tuning: predicted IoU >= 0.5 and stability >= 0.7 for the fine-tuned decoder, SAM's defaults (0.7 and 0.9) for the plain decoder, and a minimum area of 0.56 m2. Without `--head`, step 5 uses `results/P_sept02_s0/best.pt`. Each run is named after `--runs` plus `--label`: `R0_plain_test`, `R0f_test`, `R0f_dense_test`, `R0f_s1_test`, `R0f_s1_dense_test`, `R0f_s2_test`, `R0f_s2_dense_test` (the names in `config.py`). The tables and figures are then made by the analysis commands below.

### Runs R1-R7: tried, not used in the paper

Step 5 also keeps some earlier ideas for separating crowns that SAM merges. They add simple hints taken from the 2 September image. R1 adds the expected shape and size of a crown, R2 also adds the dark gaps between crowns, and R3 also adds treetops. R4 places the clicks on detected treetops instead of on a regular grid, and R5 combines treetop clicks with all the hints. R6 and R7 use the hints only on outlines that look suspicious. R3p and R5p are R3 and R5 with the original SAM decoder.

We tried these on the validation tiles only (16 tiles, 1,536 touching pairs). The plain grid with the fine-tuned decoder (R0f) separated 71.5% of the pairs. R3 separated 40.9%, R5 18.4% and R6 67.6%; R7 matched the plain grid (71.6%). R1, R2 and R4 were not run on their own. Because the hints did not help, the paper uses only R0 and R0f, and these runs were never scored on the test tiles. They stay in the code so that anyone can check or repeat them, for example:

```
python pipeline/step5_run_automatic_mode.py --pilot --split val --runs R0f,R3,R5,R6,R7
```

pipeline/run_set_A.bat (Windows) runs steps 2–5 in order; step 1 is run once separately. how_step4_was_built/ documents how step 4 was derived from the original trainer.
Runs used in the paper (names in `config.py`): plain decoder `R0_plain_test`; adapted decoder, seeds 0-2, at 1.6 m `R0f_test`, `R0f_s1_test`, `R0f_s2_test` and at 0.8 m `R0f_dense_test`, `R0f_s1_dense_test`, `R0f_s2_dense_test`.

## Set B: a second date and Temporal Affinity - `second_date/`

| Script | What it does |
| --- | --- |
| `data_prep/make_tiles.py` | Matching 2 September / 28 September tiles and crown-ID rasters |
| `data_prep/step3_cache_features.py` | SAM 2.1 features for both dates |
| `data_prep/check_alignment.py` | Offset between dates by phase correlation (median 3-5 cm per zone) |
| `samcore.py` | Shared SAM 2.1 encode/decode helpers |
| `train_fusion.py` | Trains the decoder with a fusion block: `--fusion taf` (Temporal Affinity), `avg`, `concat`, `diff`, `attn`, `taf_ms` (multi-scale); `--aux` for the teaching loss |
| `late_fusion.py` | Late fusion of two single-date decoders |
| `analyze_touching.py` | Box and point prompts: shared-edge score and spill (supplement S1) |
| `train_fusion_points.py` | Point-prompt trainer used for every set B decoder (one-date, Temporal Affinity, duplicate-date control, other blocks) |
| `automatic/auto_mode_two_dates.py` | Automatic mode with one- and two-date decoders (step 5's functions), test-time controls, late fusion |
| `automatic/rescore_pairs.py`, `report_set_b.py`, `transitions_set_b.py` | Scoring on the 5,935-pair list, set B tables and bootstrap intervals, pair transitions |
| `supplement/` | S1 (box and point prompts) and S3 (7 October, 0.2 m feature map) scoring and reports |

Exact commands for every set B run, control, table and interval are in `second_date/README.md`; the result files are in `results_paper/set_b/`.

## Analysis (CPU) - `analysis/`

```
set TREECROWN_ROOT=D:/QuebecTrees           (Windows)   or   export TREECROWN_ROOT=/path/to/QuebecTrees
python analysis/01_pair_outcomes.py          # outcome of every pair in every set A run -> results_paper/pair_outcomes.csv
python analysis/02_overall_table.py          # Table 2 (set A and plain columns)
python analysis/03_transitions.py            # Tables 4 and 5, Figs. 5 and 6, all set A numbers in Sections 5.2 and 5.4:
                                             #   tile bootstrap CIs, 2x2-tile-block bootstrap, exact counts, crown size, grid points, per-tile gains
python analysis/04_plain_and_sensitivity.py  # Table 3 (plain vs adapted) and Table 6 (40/50/60% threshold)
python analysis/05_iou_vs_coverage.py        # IoU vs coverage for merged pairs (Section 4.4, Fig. 4)
python analysis/06_rule_checks.py            # own-outline ties and raster adjacency of touching pairs (Sections 3.2, 4.4)
```

`analysis/pair_evaluation_rules.py` implements the rule: a reference crown's *own outline* is the predicted crown covering the largest share of it, if that share is at least 50%. A touching pair is separated (two different own outlines), merged (the same own outline) or missed (a crown has none: *under-covered* if all predictions together cover less than half of it, otherwise *fragmented*). Evaluation is at 10 cm.

## Figures - `figures/`

Image panels: `python figures/make_pipeline_panels.py`, `make_ivc_crop.py`, `make_cases_panels.py` (they write the PNG panels next to the `.tex` files; the panels used in the paper are included). Then compile each figure with `pdflatex fig_<name>.tex` (needs the `libertine`, `newtxmath`, `pgfplots` packages). Figures 5 and 6 (`fig_recovery.tex`, `fig_size.tex`) hold the numbers printed by `analysis/03_transitions.py`; Figures 7 and S1 (`fig_second_date_controls.tex`, `fig_fusion_by_prompt.tex`) hold set B numbers.

## Where each paper item comes from

| Paper item | Source |
| --- | --- |
| Table 1 (data) | `data_tables/`, `pipeline/step1_make_tiles.py` |
| Table 2, set A and plain columns | `analysis/02_overall_table.py` |
| Table 2, set B columns | `second_date/automatic/report_set_b.py` -> `results_paper/set_b/paper_auto_test.txt` |
| Table 3 (plain vs adapted) | `analysis/04_plain_and_sensitivity.py` |
| Table 4, denser-grid columns; Fig. 5 (grid bars) | `analysis/03_transitions.py` |
| Table 4, second-date columns; Fig. 5 (date bars) | `second_date/automatic/transitions_set_b.py` -> `results_paper/set_b/transitions_set_b.txt` |
| Table 5 (species) | `analysis/03_transitions.py` |
| Table 6 (threshold) | `analysis/04_plain_and_sensitivity.py` |
| Fig. 1, 3, 4, 7 | `figures/` |
| Fig. 2 (Temporal Affinity) | `figures/fig_temporal_affinity.tex`; code in `second_date/train_fusion.py` |
| Fig. 8 (controls), Section 5.3 | `results_paper/set_b/paper_auto_test.txt`, `transitions_set_b.txt` (commands: `second_date/README.md`) |
| Fig. 6 (crown size) | `analysis/03_transitions.py`, `figures/fig_size.tex` |
| Supplement S1-S3, Tables S1-S2, Fig. S1 | `second_date/` |

## Trained weights

Not in the repository. If shared, the trained decoders (about 17 MB each) are attached to a GitHub Release: set A decoders (seeds 0-2) and set B Temporal Affinity decoders (seeds 0-2).
