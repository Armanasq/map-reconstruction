"""Cause test for the Chapter 28 rotation error (written before running).

Observation (diag_turns.py): over 1 s windows the median rotation disagreement with the reference is 1.94 deg for cv
and 2.01 deg for KISS-ICP. The reference turns at a median 17.8 deg/s, so a clock offset of about 0.1 s between the
pose times written by the odometry and the reference's times would alone produce about that much.
Hypothesis H_time: the odometry poses are stamped at the wrong time. Rule: for each of cv and KISS-ICP, shift the
odometry times by delta in [-0.2, 0.2] s (step 5 ms) and recompute the median 1 s rotation disagreement over the first
240 s (before the jumps). Supported if the best delta brings it below 0.5 deg for both; refuted otherwise.

    python -W error -m labs.ch28.diag_offset RUN_DIR OUT_JSON
"""
import json, sys
import numpy as np
from scipy.spatial.transform import Rotation
from recon3d import spires as SP


def disagreement(t, E, ts, T, delta):
    G = SP.interp(ts, T, t + delta); w = []
    for i in range(len(t) - 10):
        if t[i] - t[0] > 240:
            break
        if not np.isfinite(G[i:i + 11, 0, 0]).all():
            continue
        D = np.linalg.inv(np.linalg.inv(G[i]) @ G[i + 10]) @ (np.linalg.inv(E[i]) @ E[i + 10])
        w.append(np.degrees(np.linalg.norm(Rotation.from_matrix(D[:3, :3]).as_rotvec())))
    return float(np.median(w)), len(w)


def main(run, out):
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); res = {}
    for v in ("cv", "kiss"):
        t, E = SP.tum(f"{run}/{v}-tum.txt")
        curve = [(float(d), *disagreement(t, E, ts, T, d)) for d in np.arange(-0.2, 0.2001, 0.005)]
        best = min(curve, key=lambda r: r[1])
        res[v] = dict(at_zero=[r for r in curve if abs(r[0]) < 1e-9][0][1], best_delta=best[0], best=best[1], windows=best[2])
        print(v, res[v], flush=True)
    res["supported"] = bool(all(res[v]["best"] < 0.5 for v in ("cv", "kiss"))); print("supported", res["supported"])
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
