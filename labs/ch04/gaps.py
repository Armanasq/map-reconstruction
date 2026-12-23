"""Chapter 4: the interpolation error against the true length of the gap, Keble College 04 reference trajectory.

    SPIRES_ROOT=<dataset root> python -W error -m labs.ch04.gaps OUT_DIR [--smoke]          (--smoke: the first 100 s)

labs/ch04/interp.py takes "every k-th pose" to be k * 50 ms apart. The file is not spaced evenly: about four spacings in ten are
shorter than 45 ms. Here a gap is chosen by its measured length. For a nominal gap G every recorded pose is taken in turn as the hidden
one; its neighbours are the poses nearest to G/2 before and G/2 after it, and the triple counts only if both lie within 5 % of G/2 from
there. The poses that the file has between its 50 ms marks make this possible at G = 50 ms as well.

The gyroscope gives a second value of the rotation error. For the same three times its integrated orientations are interpolated
in the same way, and no pose of the trajectory enters.

Checks, written before this program was run. Not blind: a separate script had shown errors of 1.6 mm and 0.36 deg at 100 ms, 6.4 mm and
0.94 deg at 200 ms, and hence a rotation slope of 1.40 between them. The 50 ms gaps alone and the gyroscope had not been looked at.
 J1 (known answer, synthetic) constant acceleration and constant angular acceleration about a fixed axis, on the file's own time stamps:
    the error at the fraction s of a gap g is s (1 - s) a g^2 / 2 within 1e-9 m and 1e-9 rad.
 J2 I1's demand on the quantity its formula speaks of: midpoint slopes between gaps of 50 and 100 ms within [1.6, 2.4], position and
    rotation.
 J3 (cause of I1) the rotation of a walking person changes too fast for the law by 200 ms. If so, the gyroscope alone shows the same
    bending: its median midpoint errors at 50, 100 and 200 ms within 15 % of the trajectory's, and its slope between 100 and 200 ms within
    0.15 of the trajectory's.
Reported: how the spacings are distributed; what "every k-th pose" really gives; a constant twist (screw), whose position error at
the middle of a gap has the closed form |w x v| g^2 / 8 for short gaps.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from recon3d import spires as S, se3
from recon3d.deskew import integrate
from recon3d.runrec import RunRecord

GAPS = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]


def triples(ts, G, tol=0.05):
    """Indices (first, hidden, last) of every pose that has a pose close to G/2 before it and one close to G/2 after it."""
    m = np.arange(len(ts))

    def nearest(t):
        j = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1); return np.where(t - ts[j - 1] <= ts[j] - t, j - 1, j)
    a, b = nearest(ts - G / 2), nearest(ts + G / 2)
    ok = (a < m) & (m < b) & (np.abs(ts - ts[a] - G / 2) <= tol * G / 2) & (np.abs(ts[b] - ts - G / 2) <= tol * G / 2)
    return a[ok], m[ok], b[ok]


def errors(ts, T, a, m, b):
    """Position error (m) and rotation error (rad) of the interpolated pose at each hidden one, and the fraction s of its gap."""
    s = (ts[m] - ts[a]) / (ts[b] - ts[a]); R = Rotation.from_matrix(T[:, :3, :3]); p = T[:, :3, 3]
    mid = R[a] * Rotation.from_rotvec((R[a].inv() * R[b]).as_rotvec() * s[:, None])
    return np.linalg.norm((1 - s)[:, None] * p[a] + s[:, None] * p[b] - p[m], axis=1), (mid.inv() * R[m]).magnitude(), s


def summary(e, scale):
    return dict(median=float(np.median(e) * scale), p95=float(np.percentile(e, 95) * scale))


def main(out, smoke=False):
    out = Path(out) / ("smoke" if smoke else "full"); seq = S.seq_dir("kb04")
    gt, imu = seq / "processed/trajectory/gt-tum.txt", seq / "raw/imu.csv"
    with RunRecord(out, dict(gaps=GAPS, tol=0.05, smoke=smoke), [gt, imu]) as rec:
        ts, T = S.tum(gt)
        if smoke:
            T = T[ts < ts[0] + 100]; ts = ts[ts < ts[0] + 100]
        dt = np.diff(ts); k2 = np.arange(0, len(ts) - 2, 2); g2 = ts[k2 + 2] - ts[k2]; s2 = (ts[k2 + 1] - ts[k2]) / g2
        res = dict(poses=len(ts), spacing_ms=dict(mean=float(dt.mean() * 1e3), median=float(np.median(dt) * 1e3), share_below_45=float((dt < 0.045).mean())),
                   every_second=dict(gap_ms_median=float(np.median(g2) * 1e3), gap_ms_5_95=np.percentile(g2 * 1e3, [5, 95]).tolist(),
                                     fraction_5_95=np.percentile(s2, [5, 95]).tolist()))
        tg, _, rate = S.imu("kb04"); near = (tg > ts[0] - 1) & (tg < ts[-1] + 1); turned = integrate(tg[near], rate[near])

        t = ts - ts[0]; acc = np.array([0.6, -0.8, 0.0]); alpha = 0.002                   # |acc| = 1 m/s^2; the angle alpha t^2 / 2 about z
        C = np.stack([se3.make(np.eye(3), 0.5 * acc * u * u) for u in t]); C[:, :3, :3] = Rotation.from_rotvec(np.c_[0 * t, 0 * t, alpha * t * t / 2]).as_matrix()
        a, m, b = triples(ts, 0.1); ep, er, s = errors(ts, C, a, m, b); g = ts[b] - ts[a]; law = s * (1 - s) * g * g / 2
        J1 = dict(n=len(m), pos_m=float(np.abs(ep - law).max()), rot_rad=float(np.abs(er - alpha * law).max())); J1["PASS"] = bool(J1["pos_m"] < 1e-9 and J1["rot_rad"] < 1e-9)

        v, w = np.array([1.3, 0.2, 0.05]), np.array([0.2, -0.3, 0.9])
        W = np.stack([se3.exp_se3(np.r_[v, w] * u) for u in t]); ep = errors(ts, W, a, m, b)[0]
        res["screw_100ms"] = dict(median_mm=float(np.median(ep) * 1e3), max_mm=float(ep.max() * 1e3), closed_form_mm=float(np.linalg.norm(np.cross(w, v)) * 0.01 / 8 * 1e3))

        res["rows"] = []
        for G in GAPS:
            a, m, b = triples(ts, G); ok = (ts[a] >= tg[near][0]) & (ts[b] <= tg[near][-1]); a, m, b = a[ok], m[ok], b[ok]; ep, er, s = errors(ts, T, a, m, b)
            q0, qm, q1 = (turned(ts[i]) for i in (a, m, b))
            eg = ((q0 * Rotation.from_rotvec((q0.inv() * q1).as_rotvec() * s[:, None])).inv() * qm).magnitude()
            f = 2 / (s * (1 - s) * (ts[b] - ts[a]) ** 2)
            res["rows"].append(dict(gap_s=G, n=len(m), pos_mm=summary(ep, 1e3), rot_deg=summary(er, 180 / np.pi), gyro_deg=summary(eg, 180 / np.pi),
                                    acceleration=float(np.median(ep * f)), angular_acceleration_deg=float(np.degrees(np.median(er * f)))))
        slope = lambda key, i: float(np.log2(res["rows"][i + 1][key]["median"] / res["rows"][i][key]["median"]))
        res["slopes"] = {f"{GAPS[i] * 1e3:.0f}-{GAPS[i + 1] * 1e3:.0f}": {k: slope(k, i) for k in ("pos_mm", "rot_deg", "gyro_deg")} for i in range(len(GAPS) - 1)}
        J2 = dict(pos=slope("pos_mm", 0), rot=slope("rot_deg", 0)); J2["PASS"] = all(1.6 <= x <= 2.4 for x in J2.values())
        ratio = [r["gyro_deg"]["median"] / r["rot_deg"]["median"] for r in res["rows"][:3]]; d = slope("gyro_deg", 1) - slope("rot_deg", 1)
        J3 = dict(gyro_over_trajectory=ratio, slope_difference=d, PASS=bool(max(abs(x - 1) for x in ratio) <= 0.15 and abs(d) <= 0.15))
        res.update(J1=J1, J2=J2, J3=J3, PASS=bool(J1["PASS"] and J2["PASS"] and J3["PASS"])); rec.extra["PASS"] = res["PASS"]
        (out / "gaps.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
