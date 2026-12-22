"""Chapter 28 follow-up: whose rotation is wrong per sweep, the odometry's or the reference's?

The gyroscope is an independent sensor. Over each interval between consecutive cv poses, compare the rotation angle
of the integrated gyro (IMU frame, no bias removed) with the angle of the reference's relative rotation and with the
angle of cv's. Angles are frame-independent, so no extrinsic calibration enters. Reported, not a check: medians and
90th percentiles of |reference - gyro| and |cv - gyro| before and after 240 s.
Result: reference within a median 0.060 deg (before 240 s) and 0.064 deg (after); cv 0.185 and 0.591 deg.
Correction, 22 Dec 2026: the sum starts at the first gyro sample inside the interval, so the piece from the pose time to that
sample, up to 2.5 ms, is left out. With --whole it is included: reference 0.063 and 0.066 deg, cv 0.186 and 0.595 deg. The
reading does not change; the default stays as published.

    python -W error -m labs.ch28.diag_gyro RUN_DIR OUT_JSON [--whole]
"""
import json, sys
import numpy as np
from scipy.spatial.transform import Rotation
from recon3d import spires as SP


def main(run, out, whole=False):
    x = np.loadtxt(SP.seq_dir("kb04") / "raw/imu.csv", delimiter=",", skiprows=1); tg = x[:, 0] + 1e-9 * x[:, 1]; w = x[:, 5:8]
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); t, E = SP.tum(f"{run}/cv-tum.txt")

    def gyro_angle(a, b):
        i, j = np.searchsorted(tg, [a, b]); tt, ww = np.r_[tg[i:j], b], w[i:j]; R = Rotation.identity()
        if whole and i and tt[0] > a:                                    # the rate at a is that of the sample before it
            tt, ww = np.r_[a, tt], w[i - 1:j]
        for wi, dt in zip(ww, np.diff(tt)):
            R = R * Rotation.from_rotvec(wi * dt)
        return np.degrees(R.magnitude())

    G = SP.interp(ts, T, t); rows = []
    for i in range(len(t) - 1):
        if not np.isfinite(G[i:i + 2, 0, 0]).all():
            continue
        ag = gyro_angle(t[i], t[i + 1])
        ar = np.degrees(Rotation.from_matrix((np.linalg.inv(G[i]) @ G[i + 1])[:3, :3]).magnitude())
        ae = np.degrees(Rotation.from_matrix((np.linalg.inv(E[i]) @ E[i + 1])[:3, :3]).magnitude())
        rows.append((t[i] - t[0], ag, ar, ae))
    r = np.array(rows); res = {}
    for lo, hi in ((0, 240), (240, 1e9)):
        s = r[(r[:, 0] >= lo) & (r[:, 0] < hi)]; dr, de = np.abs(s[:, 2] - s[:, 1]), np.abs(s[:, 3] - s[:, 1])
        res[f"{lo}s-" + ("end" if hi > 1e8 else f"{hi}s")] = dict(n=len(s), median_gyro_deg=float(np.median(s[:, 1])), ref_minus_gyro_median=float(np.median(dr)),
                                                         ref_minus_gyro_p90=float(np.percentile(dr, 90)), cv_minus_gyro_median=float(np.median(de)), cv_minus_gyro_p90=float(np.percentile(de, 90)))
    print(json.dumps(res, indent=1))
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--whole" in sys.argv)
