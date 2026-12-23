"""Chapter 40: what the reader's odometries reach over a whole walk by themselves, before the pipeline adds its rules. The targets of
milestone 5 on the page "Build it yourself".

    python -W error -m labs.ch40.plain OUT.json inertial [--smoke]            # --smoke: 20 s from 255 s on
    python -W error -m labs.ch40.plain OUT.json lidar --smoke

 lidar     recon3d.odometry.Odometry() with its defaults (Chapter 28)
 inertial  recon3d.inertial.InertialOdometry with its defaults (Chapter 29): every sweep goes into the map, no registration is refused
Checks, written before the run:
  A1 (accounting) every sweep has a pose, but for a first one that begins before the IMU recording
  A2 (second code) the ATE equals that of labs/ch28/odom.py within 1e-6 m
  A3 smoke only: the inertial one stays below 3 cm on these 20 s, where Chapter 29's page has 1.0 cm
Predictions: `inertial` ends within 2 cm of the 5.9 cm of the pipeline's tracker. `lidar` gets lost after about 240 s, ATE above 1 m.
The first run did both over the whole walk. `inertial` finished. `lidar` slowed down so much that it was stopped at 77 % of the walk, and a second
try over 320 s at 76 % of those. Its prediction for the whole walk is not judged. The record holds its 20 s from 255 s on.
"""
import json, sys
from pathlib import Path

import numpy as np

from labs.ch28 import odom as O
from recon3d import pipeline as L, spires as SP
from recon3d.inertial import InertialOdometry
from recon3d.odometry import Odometry, read_sweep


def one(job):
    kind, smoke = job; sw, imu = SP.Sweeps("kb04"), SP.imu("kb04"); o = Odometry() if kind == "lidar" else InertialOdometry(imu, L.T_IMU_LIDAR); skipped, failed = 0, None
    todo = range(2550, 2750) if smoke else range(len(sw))
    for k in todo:
        P, t = read_sweep(sw[k])
        if kind == "inertial" and k == 0 and t.min() < imu[0][0]:
            skipped += 1; continue
        try:
            o.step(P, t)
        except (ValueError, np.linalg.LinAlgError) as why:                  # the course's own class has no rule for this: it ends here
            failed = f"sweep {k}: {why}"; break
    t = np.array(o.times); X = SP.T_BASE_LIDAR @ np.array(o.poses) @ np.linalg.inv(SP.T_BASE_LIDAR); ref = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    _, e = L.against_reference(t, X, ref); known = np.flatnonzero(np.isfinite(e)); ate = float(np.sqrt(np.nanmean(e**2))); part = {}
    for s in (60, 120, 240, 300):                                            # the ATE of the first s seconds, aligned by themselves
        k = t - t[0] < s
        if t[-1] - t[0] > s:
            part[str(s)] = float(np.sqrt(np.nanmean(L.against_reference(t[k], X[k], ref)[1] ** 2)))
    r = dict(sweeps=len(todo), poses=len(t), skipped=skipped, failed=failed, ate_m=ate, worst_m=float(e[known].max()), first_seconds_ate_m=part)
    r["A1"] = len(t) + skipped == len(todo); r["A2"] = abs(O.score(t, X, ref)["ate_m"] - ate) < 1e-6
    if smoke and kind == "inertial":
        r["A3"] = ate < 0.03
    print(kind, json.dumps(r), flush=True); return kind, r


if __name__ == "__main__":
    out, kind = Path(sys.argv[1]), sys.argv[2]
    r = json.loads(out.read_text()) if out.exists() else {}; r[kind] = one((kind, "--smoke" in sys.argv))[1]
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(r, indent=1))
