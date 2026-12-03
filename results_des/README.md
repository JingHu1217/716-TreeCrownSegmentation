# Results: point prompts, second image date and automatic mode (Desmond Wang, up to 2026-12-02)

Score tables, per-run logs, automatic-mode scores and the scripts that made them. Large files (per-crown scores, outline maps,
model weights, cached SAM features) are not in the repo.

- **Splits:** validation = 16 tiles (zones 1-2); test = zone 3 (33 tiles), scored once with settings fixed on validation.
- **Numbers:** mean ± standard deviation over training seeds 0-2 unless a file says "seed 0". 95% ranges come from 5,000 resamples of tiles.
- **Touching pairs:** Jing's list (`tiles/touching_pairs.csv`): test 5,935 pairs (3,762 different species, 2,173 same species), validation 1,536.

## Start here

| Question | File |
|---|---|
| Automatic mode, test: Sept 2 alone, Sept 28 alone, Temporal Affinity (Sept 2 + Sept 28) and its controls (copy test, another tile's Sept 28, Temporal Affinity trained on Sept 2 twice), all fusion methods, late fusion; clicks every 1.6 m and 0.8 m; separated / merged / missed by species type, F1, differences with 95% ranges | `summaries/paper_auto_test.txt` |
| The same on validation, plus Sept 2 + Oct 7 | `summaries/paper_auto_val.txt` |
| Test table as one CSV (separated, merged, missed, F1) | `summaries/results_test_2026-12-02.csv` |
| One row per touching pair per run | `automatic_mode/pairs_test.csv.gz`, `pairs_val.csv.gz` |
| Plain SAM in automatic mode (Jing's `tool/auto_cues.py --runs R0`, unchanged: filters tuned on validation, test scored once, 1.6 m clicks) | `plain_sam/test_summary.csv`, `plain_sam/val_tuning_R0.csv` |
| Prompted (one box or one click per crown), Oct 7 as the second date | `summaries/gate_oct07_val.txt` (seed 0, all methods), `gate_oct07_seeds_val.txt` (point Temporal Affinity, seeds 0-2) |
| Point prompts, whole crown, all methods | `summaries/points_report.txt`, `points_summary.csv` |
| Point prompts, fusion on the 0.2 m grid | `summaries/points_fine_report.txt`, `points_fine_summary.csv` |
| Touching crowns with box prompts (shared edge, spill) | `summaries/boundary_box/` |
| Touching crowns with point prompts | `summaries/boundary_point/` (`_PF_` = 0.2 m grid) |
| Ablation write-up of Nov 19 (prompted only; written before the automatic-mode and Oct 7 work) | `report/TreeCrown_Ablation_Report_Nov19.md` / `.pdf` |

## Key numbers (automatic mode, test, from `summaries/paper_auto_test.txt`)

- **Touching pairs separated, clicks every 1.6 m:** Sept 2 alone 72.8 ± 0.6%; Temporal Affinity (Sept 2 + Sept 28) 76.3 ± 0.5%, a gain of +3.5 points [+2.3, +4.9].
- **Capacity control.** Temporal Affinity trained on Sept 2 twice has the same parameters but no second-date information. It reaches 74.2 ± 1.0%.
  - The second date's own effect is +2.1 [+0.9, +3.5] (different species +2.5 [+1.1, +3.9], same species +1.6 [+0.2, +3.0]; F1 +1.8 [+0.8, +2.9]).
  - At 0.8 m clicks it is +1.8 [+0.7, +3.0].
- **Where the gain comes from:** fewer missed crowns (crowns in pieces 9.8% -> 6.9%), not fewer merges. Same-species merges are not fixed (11.7% -> 13.6%).
- **Fusion methods, separated at 1.6 m:** Temporal Affinity 76.3, Temporal Affinity + teaching loss 75.4, join 75.1, Temporal Affinity multi-scale 75.1, difference 74.9, attention 74.6, average 73.1.
  - Attention minus Temporal Affinity: -1.7 [-3.0, -0.5] at 1.6 m and -0.8 [-1.7, -0.1] at 0.8 m; F1 -1.5 at both.
  - The ranking is the same as on validation.
- **Late fusion** (two single-date models' outputs averaged per click): 70.4%, below Sept 2 alone (-2.4 [-4.1, -0.7]). It has fewer merges but more missed crowns.
- **Plain SAM:** filters tuned on validation (tau 0.7, stability 0.9) give 4.8% separated on test, F1 0.104 (validation 20.1%, F1 0.231).
- **Oct 7 instead of Sept 28** (validation, 1.6 m): 74.4% vs 75.2% with Sept 28 (-0.8 [-2.2, +0.8]) and 72.2% with Sept 2 alone. At 0.8 m it is 1.5 points below Sept 28 [-2.3, -0.4]. No gain for same-species pairs.

## Folders

- `summaries/` - summary tables (txt to read, csv for numbers).
- `automatic_mode/` - per-tile counts for every automatic-mode run, scored on Jing's list.
  - File names: `<split>__<run>__<variant>__g<step>.csv`.
    - Variant: `normal`; `dup` = second date replaced by a Sept 2 copy at use time (copy test); `other` = another tile's second date.
    - `g32` = clicks every 1.6 m; `g16` = every 0.8 m.
  - Columns: crowns found (`tp`, `gt`, `pred`), and per touching-pair type (`diff` = different species, `same`) the pairs, separated (`sep`) and merged (`mrg`).
  - `pairs_<split>.csv.gz` has one row per touching pair per run, with these columns: zone, tile, crown_a, crown_b, same_species, species_a, species_b, smaller_area_m2, run, seed, grid (m), variant, outcome, n_grid_points_a/b.
    - `outcome` is one of separated / merged / missed_insufficient / missed_fragmented.
    - missed_insufficient = less than 50% of a crown is covered by all outlines together. missed_fragmented = at least 50% is covered, but by no single outline.
- `plain_sam/` - output of Jing's `tool/auto_cues.py --runs R0`.
- `runs/<run>/` - `summary.csv` (validation/test overlap and edge score printed by the trainer) and `run_log.txt` for every training run. For the paper, use the summaries above: they choose settings on validation and score test once.
- `oct07/` - Oct 7 alignment against Sept 2 per tile, plain SAM on validation, side-by-side figure (Sept 2 / Sept 28 / Oct 7).
- `code/` - the scripts. They ran from a working folder `<root>/tools`, with the data in `<root>` (tiles, features, results). Shell scripts need `TREECROWN_REPO` set to this repository's folder.
  - Automatic mode: `auto_dates.py` (Jing's `tool/auto_cues.py` procedure with R0f settings tau 0.5 / stability 0.7, and her paint / score / pair functions taken unchanged; it fuses the two dates first), `rescore_auto.py` (scores saved outlines on Jing's list), `paper_report.py`, `run_auto_paper.sh`, `run_taf_copy.sh`, `run_paper_items.sh`.
  - Oct 7: `add_date.py`, `run_oct07_*.sh`, `gate_oct07_*.py`.
  - Prompted scoring: `boundary_scoring.py`, `*_report.py`.
  - Training: the point-prompt trainer is `tool/train_fusion_points.py` (generated from Jing's `code/train_fusion.py` by `tool/make_point_trainer.py`). The 0.2 m variant is `code/train_fusion_points_fine.py` (made by `make_fine_trainer.py`).
  - Tiles without ArcGIS: `make_tiles_rasterio.py`. Reproduction of Jing's published numbers: `repro_check.py`.

## Run names

- **Box prompts** (Jing's `code/train_fusion.py`):
  - `B1_sept02` = Sept 2 alone; `F2_avg` = average; `F3_concat` = join; `F4_diff` = difference; `F5_attn` = attention.
  - `F6_taf` = Temporal Affinity; `F6b_taf_aux` = Temporal Affinity + teaching loss; `F7_taf_ms` = Temporal Affinity, multi-scale.
  - `L1_late` = late fusion; `B07_*` = Oct 7 as the second date.
- **Point prompts, fusion on SAM's 0.8 m grid:** `P_sept02` / `P_sept28` / `P_oct07` = one date alone; `P_avg`, `P_concat`, `P_diff`, `P_attn`, `P_taf`, `P_taf_aux`, `P_taf_ms` as above; `P07_*` = Oct 7 as the second date.
- **Point prompts, fusion on the 0.2 m grid:** `PF_*`.
- **Controls:**
  - `P_taf_copy` = Temporal Affinity trained with Sept 2 fed twice (capacity control).
  - `L_late` (automatic mode only) = per-click average of the `P_sept02` and `P_sept28` outputs of the same seed.
- `_s0`, `_s1`, `_s2` = training seed. `baseline0_val` and `repro_check` = reproductions of Jing's published numbers.
- Unless named otherwise, the main date is Sept 2 and the second date is Sept 28. Temporal Affinity is Jing's design. Attention, teaching loss, multi-scale and late fusion were added by Desmond.
