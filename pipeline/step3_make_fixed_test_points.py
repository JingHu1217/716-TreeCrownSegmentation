# Step 3: save the fixed point prompts used to score the decoder on validation/test crowns.
# (Code for "Temporal Affinity: Adding a Temporal Dimension to the Segment Anything Model for Tree Crown Delineation"; commands in README.md, Set A)
"""Turns pipeline/fixed_test_points.csv (one fixed point per validation and test crown) into ROOT/features/eval_points.pt,
so every decoder is scored on exactly the same points.
Usage: python pipeline/step3_make_fixed_test_points.py [ROOT]   (default ROOT = TREECROWN_ROOT, else D:/QuebecTrees)"""
import os, sys, numpy as np, pandas as pd, torch
here = os.path.dirname(os.path.abspath(__file__))
root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("TREECROWN_ROOT", r"D:\QuebecTrees")
out = os.path.join(root, "features", "eval_points.pt")
d = pd.read_csv(os.path.join(here, "fixed_test_points.csv"))
pts = {}
for (z, t), g in d.groupby(["zone", "tile"], sort=False):
    pts[(int(z), t)] = dict(ids=[int(c) for c in g.crown_id],
                            centre=g[["centre_x", "centre_y"]].to_numpy(np.float32),
                            jitter=g[["jitter_x", "jitter_y"]].to_numpy(np.float32))
torch.save(pts, out)
print(f"wrote {out}: {len(pts)} tiles, {len(d)} crowns ({(d.split == 'val').sum()} val, {(d.split == 'test').sum()} test)")
