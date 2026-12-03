"""Pair-level evaluation used in the paper (Section IV-C).

own outline : a predicted crown that covers >= 50% of a reference crown (predicted crowns never overlap,
              so a reference crown has at most one).
separated   : both crowns of a touching pair have an own outline, and they are different predicted crowns
merged      : both crowns have an own outline, and it is the same predicted crown
missed      : at least one crown has no own outline
  - insufficient coverage : that crown is covered < 50% in total by all predicted crowns together
  - fragmented            : covered >= 50% in total, but no single predicted crown covers 50%
Crowns touching the tile edge and pairs whose species is unknown are excluded.
Evaluation is on the 10 cm grid (reference crown_id map subsampled [1::2, 1::2]).
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import TILES, OUTLINES

PAIRS = pd.read_csv(os.path.join(TILES, "touching_pairs.csv"))
PAIRS = PAIRS[(PAIRS.zone == 3) & PAIRS.pair_type.isin(["mixed", "same"])]
CROWNS = pd.read_csv(os.path.join(TILES, "crowns.csv"))
CROWNS = CROWNS[CROWNS.zone == 3].set_index("cid")
TEST = (pd.read_csv(os.path.join(TILES, "tiles.csv"))
        .query("split == 'test'").drop_duplicates("tile").tile.tolist())


def reference(tile, step=2):
    """Reference crown ids for a test tile; step=2 -> 512x512 (10 cm), step=1 -> 1024x1024 (5 cm)."""
    cid = np.load(os.path.join(TILES, "z3", f"{tile}.npz"))["crown_id"].astype(np.int64)
    return cid[1::2, 1::2] if step == 2 else cid


def outlines(run, tile):
    return np.load(os.path.join(OUTLINES, f"{run}_z3_{tile}.npz"))["outlines"].astype(np.int64)


def crown_states(lab, cid, thr=0.5):
    """For every reference crown: ('own', predicted id) / ('fragmented', None) / ('insufficient', None)."""
    area = np.bincount(cid.ravel())
    m = (cid > 0) & (lab > 0)
    covered = np.bincount(cid[m], minlength=len(area))                       # union of all predictions
    key, inter = np.unique(cid[m] * 100000 + lab[m], return_counts=True)
    best = np.zeros(len(area)); best_id = np.zeros(len(area), np.int64)
    for k, n in zip(key, inter):
        c, p = k // 100000, k % 100000
        if n > best[c]: best[c], best_id[c] = n, p
    out = {}
    for c in np.nonzero(area)[0]:
        if c == 0: continue
        if best[c] >= thr * area[c]: out[c] = ("own", best_id[c])
        elif covered[c] >= thr * area[c]: out[c] = ("fragmented", None)
        else: out[c] = ("insufficient", None)
    return out


def pair_table(run, thr=0.5):
    """One row per evaluated touching pair: outcome (separated/merged/missed) and missed type."""
    rows = []
    for tile in TEST:
        cid = reference(tile)
        border = set(np.unique(np.concatenate([cid[0], cid[-1], cid[:, 0], cid[:, -1]])).tolist())
        ids = set(np.unique(cid).tolist()) - border - {0}
        st = crown_states(outlines(run, tile), cid, thr)
        for r in PAIRS[PAIRS.cid_a.isin(ids) & PAIRS.cid_b.isin(ids)].itertuples():
            (sa, pa), (sb, pb) = st[r.cid_a], st[r.cid_b]
            if sa == "own" and sb == "own":
                out, why = ("merged" if pa == pb else "separated"), ""
            else:
                out = "missed"
                why = "insufficient" if "insufficient" in (sa, sb) else "fragmented"
            rows.append(dict(tile=tile, a=r.cid_a, b=r.cid_b, pair_type=r.pair_type, outcome=out, missed_type=why))
    return pd.DataFrame(rows)
