# Set B: an image from a later date (Desmond)

This folder reproduces Section 5.3 and supplement S1-S3. Fill in each slot below with the exact command and the output file it writes.

## 1. Data
- Tiles for 2 and 28 September (and 7 October for S3): `python data_prep/make_tiles.py ...`  **[command]**
- Features for each date: `python data_prep/step3_cache_features.py ...`  **[command]**
- Alignment between dates: `python data_prep/check_alignment.py ...`  **[command]** -> median offsets 3-5 cm (28 Sep), 4-7 cm (7 Oct)

## 2. Training (three seeds each)
- One-date decoder, set B: **[command]**
- Temporal Affinity: `python train_fusion.py --fusion taf --seed {0,1,2} ...`  **[full command]**
- Duplicate-date control (2 September in both inputs): **[command]**
- Other blocks: `--fusion avg | concat | diff | attn | taf_ms`, teaching `--aux 0.1`: **[commands]**
- Late fusion: `python late_fusion.py ...`  **[command]**

## 3. Automatic mode on the test tiles
- `python ../pipeline/step5_run_automatic_mode.py ...` for each set B decoder at 1.6 m and 0.8 m: **[commands]**
- Test-time controls (copy of the main date; second date of another tile): **[script / flags]**

## 4. Scoring on the 5,935-pair list
- Script that scores set B with `../analysis/pair_evaluation_rules.py` and writes the second-date columns of Tables 2 and 4, the species split and the bootstrap intervals (separation gains, gain beyond the duplicate-date control, F1 difference): **[script]**
- Intervals in the paper: fragmented vs under-covered recovery (9.3 points, CI 3.0-15.2), Temporal Affinity minus join (+1.2, CI 0.3-2.1 at 1.6 m; +0.5, CI -0.2 to 1.3 at 0.8 m), gains over one date and over the duplicate-date control, F1 difference. Add the script that computes them. Fig. 8 values and the set B precision SD (0.033) were checked by Desmond.

## 5. Supplement
- S1, box and point prompts (shared edge, spill): `python analyze_touching.py ...` **[command]**; Table S1
- S2, fusion blocks in automatic mode: Table S2 **[source of numbers]**
- S3, 7 October and the 0.2 m feature map (validation tiles): **[commands]**

## 6. Result files
Put the set B summary CSVs and per-pair outcomes in `../results_paper/set_b/` so the numbers can be checked without rerunning.
