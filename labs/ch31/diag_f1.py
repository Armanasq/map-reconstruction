"""Cause test for F1 of refine.py (smoke: position error 3.02 -> 4.65 cm while rotation halved and thickness fell).

    python -W error -m labs.ch31.diag_f1 POSES_NPZ OUT.json

Hypothesis H_gauge: a map made from the trajectory itself fixes the poses relative to each other, not where the whole
trajectory sits; the refinement moves all poses together, and that common motion is the added position error.
Rule, written before running: H_gauge is supported if, after one rigid alignment (Umeyama, rotation and translation,
no scale) of the refined positions to the true ones, the median position error is at most half of the injected
median (the F1 criterion, modulo one rigid motion); refuted otherwise. Also reported: the same after one rigid
alignment per 10 s block (a slowly varying common motion).
"""
import json, sys
from pathlib import Path

import numpy as np

from labs.ch28 import odom as O


def aligned_err(P, Q):
    R, t = O.umeyama(Q, P); return np.linalg.norm(Q - (P @ R.T + t), axis=1)


if __name__ == "__main__":
    z = np.load(sys.argv[1]); T, S0, R_ = z["truth"][:, :3, 3], z["start"][:, :3, 3], z["refined"][:, :3, 3]; t = z["t"]
    inj = float(np.median(np.linalg.norm(S0 - T, axis=1))); raw = float(np.median(np.linalg.norm(R_ - T, axis=1)))
    rig = float(np.median(aligned_err(R_, T))); blk = np.floor((t - t[0]) / 10).astype(int)
    per = float(np.median(np.concatenate([aligned_err(R_[blk == b], T[blk == b]) for b in np.unique(blk)])))
    res = dict(injected_median_m=inj, refined_median_m=raw, refined_after_one_rigid_m=rig, refined_after_rigid_per_10s_m=per,
               start_after_one_rigid_m=float(np.median(aligned_err(S0, T))), H_gauge="supported" if rig <= inj / 2 else "refuted")
    print(json.dumps(res, indent=1)); Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
