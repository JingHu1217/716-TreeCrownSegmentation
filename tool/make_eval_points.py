"""Turns Desmond's tool\\eval_points.csv into data\\features\\eval_points.pt, so Jing's point runs are scored on
exactly the same fixed points as Desmond's (checked: the centre points also match Jing's own tiles exactly).
Usage: python tool\\make_eval_points.py [ROOT]   (default ROOT = ..\\data next to this folder)"""
import os, sys, numpy as np, pandas as pd, torch
here = os.path.dirname(os.path.abspath(__file__))
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "data")
out = os.path.join(root, "features", "eval_points.pt")
d = pd.read_csv(os.path.join(here, "eval_points.csv"))
pts = {}
for (z, t), g in d.groupby(["zone", "tile"], sort=False):
    pts[(int(z), t)] = dict(ids=[int(c) for c in g.crown_id],
                            centre=g[["centre_x", "centre_y"]].to_numpy(np.float32),
                            jitter=g[["jitter_x", "jitter_y"]].to_numpy(np.float32))
torch.save(pts, out)
print(f"wrote {out}: {len(pts)} tiles, {len(d)} crowns ({(d.split == 'val').sum()} val, {(d.split == 'test').sum()} test)")
