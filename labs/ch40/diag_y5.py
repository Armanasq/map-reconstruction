"""Chapter 40: why does the system's map from the reference poses score 0.14 higher in precision at 10 cm than the lab's (check Y5)?

    python -W error -m labs.ch40.diag_y5 OUT.json

Both place every 5th sweep with the reference trajectory and keep one point per 10 cm voxel. They differ in how a sweep is de-skewed: the lab carries
the motion from the pose before on through the sweep (constant velocity), the system uses the gyroscope and the positions of the neighbouring poses.
They also differ in the point a voxel keeps: the first one in it, or the mean.
Test, on sweeps 2550 to 3549 of kb04, scored by the same scorer against the survey within the walk's box and 30 m around it:
 lab      the lab's de-skewing and its first point per voxel (labs/ch28/odom.py, as in labs/ch30/loops.py map_scores)
 swapped  the lab's de-skewing, the system's voxel means
 system   recon3d.pipeline
Rule, written before the run: the test can decide if system - lab is at least 0.05. The de-skewing is the cause if at least 80 % of that difference
lies between `swapped` and `system`; the voxel's point is the cause if at most 20 % does. In between: both, or something else, undecided.
(The first wording said "if swapped closes 80 %", which is the wrong way round; the quantity computed, closed_by_deskewing, is as it was in the run.)
"""
import json, sys
from pathlib import Path

import numpy as np

from labs.ch28 import odom as O
from recon3d import pipeline as L, spires as SP
from recon3d.accumulate import accumulate


def main(file):
    sw, imu = SP.Sweeps("kb04"), SP.imu("kb04"); ref = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); z = np.load("results/ch40/system/kb04/track.npz")
    t = z["t"]; n = np.searchsorted(sw.t, t, "right") - 1; k = (n >= 2550) & (n < 3550); t, n = t[k], n[k]; G = SP.interp(*ref, t); Xs = G @ SP.T_BASE_LIDAR; placed = L.Placed(sw, imu, t, G)
    lo, hi = G[:, :3, 3].min(0)[:2] - 30, G[:, :3, 3].max(0)[:2] + 30; inside = lambda P: P[np.all((P[:, :2] > lo) & (P[:, :2] < hi), axis=1)]; lab, mine = [], []
    for i in range(5, len(t), 5):
        p, tau = O.sweep_points(sw[n[i]]); xi = O.log6(np.linalg.inv(Xs[i - 1]) @ Xs[i]) / (t[i] - t[i - 1])
        lab.append(inside(O.deskew(p, tau, float(np.median(tau)), xi) @ Xs[i][:3, :3].T + Xs[i][:3, 3])); mine.append(inside(placed[i][0]))
    maps = dict(lab=O.voxel_down(np.vstack(lab), 0.1), swapped=accumulate(lab, 0.1).means(), system=accumulate(mine, 0.1).means())
    r = L.score(maps, G[:, :3, 3], L.survey_near(SP.tls_path("kb04"), lo - 1, hi + 1), side=10.0); p = {m: r[m]["precision 0.1"] for m in maps}; gap = p["system"] - p["lab"]
    shift = np.concatenate([np.linalg.norm(a - b, axis=1) for a, b in zip(lab, mine) if len(a) == len(b)]); closed = 1 - (p["swapped"] - p["lab"]) / gap
    out = dict(maps=r, gap=gap, closed_by_deskewing=closed, moved_m=dict(zip(("median", "90 %", "99 %"), np.percentile(shift, [50, 90, 99]).tolist())), can_decide=bool(gap >= 0.05),
               verdict="de-skewing" if closed >= 0.8 else "point of the voxel" if closed <= 0.2 else "undecided")
    Path(file).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
