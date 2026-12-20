"""Cause test for S1 of sessions.py with the LiDAR-inertial trajectories (smoke: S1 FAIL 1.36 m, 2.27 deg; S2 PASS
3.15 cm, 0.30 deg; S3 PASS 14 loops).

    python -W error -m labs.ch30.diag_s1 SESSIONS_DIR TUM_03 TUM_04 OUT.json [--full]

Hypothesis H_local: the loops are right (S2) and the error comes from the trajectories themselves. S1 compares the
estimate with the transform between the two whole trajectories' alignments to their references; at the few places
where the loops are, each trajectory's pose differs from that global alignment by its local error, which on these
walks reaches a metre (Chapter 28's hands-on: LiDAR-inertial worst 1.34 m, near the start).
Test: rebuild each loop's estimate of T_43 with the loop's relative pose replaced by the references' relative pose
(X04_b G04_b^-1 G03_a X03_a^-1), and combine them with the same robust mean. Rule, written before running: H_local
is supported if this loop-free estimate is within 0.3 m and 1 deg of the sessions.py estimate and more than 0.3 m or
1 deg from the S1 reference transform; refuted otherwise.
"""
import json, sys
from pathlib import Path

import numpy as np

from labs.ch27 import register as RG
from labs.ch30 import sessions as SS
from recon3d import spires as SP

if __name__ == "__main__":
    d, ta, tb_, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    z = np.load(d / "sessions.npz"); sa, sb = SS.session(SS.A, None if "--full" in sys.argv else 120.0, "lio", ta), SS.session(SS.B, source="lio", path=tb_)
    G = {k: SP.tum(SP.seq_dir(k) / "processed/trajectory/gt-tum.txt") for k in (SS.A, SS.B)}; Ts = []
    for a, b in z["loops"]:
        Ga = SP.interp(*G[SS.A], [sa["t"][a]])[0] @ SP.T_BASE_LIDAR; Gb = SP.interp(*G[SS.B], [sb["t"][b]])[0] @ SP.T_BASE_LIDAR
        if np.isfinite(Ga[0, 0]) and np.isfinite(Gb[0, 0]):
            Ts.append(sb["X"][b] @ np.linalg.inv(Gb) @ Ga @ np.linalg.inv(sa["X"][a]))
    T, w = SS.robust_mean(Ts); est, Tref = z["T"], z["Tref"]
    e_est, e_ref = RG.err(est, T), RG.err(Tref, T)
    res = dict(loops=len(Ts), inliers_loopfree=int((w >= 0.5).sum()), loopfree_vs_estimate=dict(m=e_est[0], deg=e_est[1]), loopfree_vs_reference=dict(m=e_ref[0], deg=e_ref[1]),
               estimate_vs_reference=dict(zip(("m", "deg"), RG.err(Tref, est))))
    res["H_local"] = "supported" if (e_est[0] <= 0.3 and e_est[1] <= 1.0 and (e_ref[0] > 0.3 or e_ref[1] > 1.0)) else "refuted"
    print(json.dumps(res, indent=1)); out.write_text(json.dumps(res, indent=1))
