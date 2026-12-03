"""Paths used by all analysis and figure scripts.

Set the environment variable TREECROWN_ROOT to the data folder (the one that contains
`tiles/` and `results/`), or edit ROOT below. Default: D:/QuebecTrees (Jing's laptop).
"""
import os

ROOT = os.environ.get("TREECROWN_ROOT", "D:/QuebecTrees")
TILES = os.path.join(ROOT, "tiles")                     # tiles.csv, crowns.csv, touching_pairs.csv, z3/<tile>.npz
AUTO = os.path.join(ROOT, "results", "auto_cues")       # pilot_summary_*.csv
OUTLINES = os.path.join(AUTO, "pilot_outlines")         # <run>_z3_<tile>.npz  (key "outlines", 512x512, 10 cm)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_paper")               # tables written by the analysis scripts
FIG = os.path.join(HERE, "figures_out")                 # figures written by the figure scripts
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)

# Saved automatic-mode outlines on the 33 test tiles (zone 3), written by tool/auto_cues.py
# (FINAL_CHECKS.bat and PLAIN_SAM_AUTO_TEST.bat). Run r = training seed r of the fine-tuned decoder.
RUNS = {
    "plain": "R0_plain_test",          # original SAM 2.1 decoder, 1.6 m grid
    "c0": "R0f_test",    "f0": "R0f_dense_test",       # seed 0: 1.6 m / 0.8 m grid
    "c1": "R0f_s1_test", "f1": "R0f_s1_dense_test",    # seed 1
    "c2": "R0f_s2_test", "f2": "R0f_s2_dense_test",    # seed 2
}
SUMMARIES = {  # crown-level and pair-level summaries written by auto_cues.py
    "plain": "pilot_summary_plain_test.csv",
    "1.6": ["pilot_summary_test.csv", "pilot_summary_s1_test.csv", "pilot_summary_s2_test.csv"],
    "0.8": ["pilot_summary_dense_test.csv", "pilot_summary_s1_dense_test.csv", "pilot_summary_s2_dense_test.csv"],
}
