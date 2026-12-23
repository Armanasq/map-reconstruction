"""Chapter 4: how well poses interpolate, measured on the Keble College 04 reference trajectory.

    SPIRES_ROOT=<dataset root> python -m labs.ch04.interp OUT_DIR

The trajectory is thinned to every k-th pose (k = 2, 4, 8, 16, 32), and the dropped poses are interpolated from the kept
ones with recon3d.spires.interp (slerp for rotation, linear for position), the routine Chapter 1 uses for every return.
The error is the distance between interpolated and recorded position and the angle of the relative rotation.

Prediction, written before running: for motion with a continuous second derivative the midpoint error of linear
interpolation is |a| dt^2 / 8, so the error grows as dt^2.
 I1 the slope of log(median position error) against log(dt) between k = 2 and k = 4 lies in [1.6, 2.4]; the same for
    rotation.
 I2 (known answer, synthetic) the same routine is exact for the motion it models, a constant rotation rate together
    with a constant translational velocity in the world frame, sampled on the file's time stamps: every interpolated
    rotation-matrix entry and position within 1e-9.
    Revised before the first run: the first wording said "a constant-velocity screw motion". A screw moves the position
    along a helix, which linear interpolation does not reproduce; that case is reported (screw_max_pos_m), not checked.
History: the first run failed I1 (rotation slope 1.52; position 1.93 passed). Cause test: the median pools dropped poses
at different fractions s of the gap (for k = 4: s = 1/4, 1/2, 3/4), and the error of linear interpolation at s is
s (1 - s) a dt^2 / 2, so a pooled median grows more slowly than dt^2 (as log2(3) = 1.58 between k = 2 and 4 if every
pose were at s = 1/4 or 3/4). Measured at midpoints only, the slopes are 2.19 for position and 1.80 for rotation. The
criterion was wrong for the quantity it named. I1 is kept as written and reported failed; the midpoint errors and slopes
are now reported as `mid`.
Correction: that explanation was not enough, and dt = k * 50 ms was wrong. About four spacings in ten are shorter than 45 ms, so
"every second pose" makes gaps of 50 to 100 ms (median 80) and the hidden pose lies anywhere between 0.13 and 0.88 of its gap. The errors
of `mid` therefore belong to shorter gaps than they are labelled with, about half the true value at 100 ms. labs/ch04/gaps.py chooses gaps
by the clock. At true midpoints the rotation slope between 100 and 200 ms is 1.40, so I1 fails for the rotation there too: a walking person's
turning changes within 200 ms, and the gyroscope shows the same slope. This program and its record are kept as they were run.
Reported: the pose spacing of the file, errors per k (median, 95th percentile, maximum), and the error at the native
spacing extrapolated from k = 2 by dt^2, which is a prediction and is labelled as one.
"""
import json, sys
from pathlib import Path
import numpy as np
from recon3d import spires as S, se3
from recon3d.runrec import RunRecord

KS = [2, 4, 8, 16, 32]


def errors(ts, T, k):
    keep = np.zeros(len(ts), bool); keep[::k] = True; keep[-1] = True
    q = np.nonzero(~keep)[0]
    G = S.interp(ts[keep], T[keep], ts[q], max_gap=np.inf)
    ok = np.isfinite(G[:, 0, 0]); q, G = q[ok], G[ok]
    dp = np.linalg.norm(G[:, :3, 3] - T[q, :3, 3], axis=1)
    Rr = np.einsum("nji,njk->nik", G[:, :3, :3], T[q, :3, :3])
    da = np.degrees(np.arccos(np.clip((np.trace(Rr, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return dp, da


def midpoint(ts, T, k):
    keep = np.arange(0, len(ts), k); q = keep[:-1] + k // 2
    G = S.interp(ts[keep], T[keep], ts[q], max_gap=np.inf); ok = np.isfinite(G[:, 0, 0]); q, G = q[ok], G[ok]
    Rr = np.einsum("nji,njk->nik", G[:, :3, :3], T[q, :3, :3])
    return (float(np.median(np.linalg.norm(G[:, :3, 3] - T[q, :3, 3], axis=1)) * 1e3),
            float(np.median(np.degrees(np.arccos(np.clip((np.trace(Rr, axis1=1, axis2=2) - 1) / 2, -1, 1))))))


def main(out):
    out = Path(out); gt = S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"
    with RunRecord(out, dict(k=KS), [gt]) as rec:
        ts, T = S.tum(gt); dt = np.diff(ts)
        res = dict(poses=int(len(ts)), dt_median_s=float(np.median(dt)), dt_min_s=float(dt.min()), dt_max_s=float(dt.max()),
                   duration_s=float(ts[-1] - ts[0]), rows=[])
        for k in KS:
            dp, da = errors(ts, T, k)
            res["rows"].append(dict(k=k, dt_s=float(k * np.median(dt)), n=int(len(dp)),
                                    pos_mm=dict(median=float(np.median(dp) * 1e3), p95=float(np.percentile(dp, 95) * 1e3), max=float(dp.max() * 1e3)),
                                    rot_deg=dict(median=float(np.median(da)), p95=float(np.percentile(da, 95)), max=float(da.max()))))
        r2, r4 = res["rows"][0], res["rows"][1]
        slope = lambda a, b: float(np.log(b / a) / np.log(2))
        I1 = dict(pos=slope(r2["pos_mm"]["median"], r4["pos_mm"]["median"]), rot=slope(r2["rot_deg"]["median"], r4["rot_deg"]["median"]))
        I1["PASS"] = bool(1.6 <= I1["pos"] <= 2.4 and 1.6 <= I1["rot"] <= 2.4)
        # synthetic screw motion on the file's own time stamps: v = 1.3 m/s, w = 0.9 rad/s about a tilted axis
        w = np.array([0.2, -0.3, 0.9]); v = np.array([1.3, 0.2, 0.05]); tt = ts - ts[0]
        Ts = np.stack([se3.exp_se3(np.r_[v, w] * t) for t in tt])
        Gs = S.interp(ts[::2], Ts[::2], ts[1::2], max_gap=np.inf); ok = np.isfinite(Gs[:, 0, 0])
        # slerp + linear position interpolate a screw exactly only if the translation is along the axis; use a pure
        # rotation about the origin plus constant velocity in the world instead, which is what the routine models
        Tc = np.stack([se3.make(se3.exp_so3(w * t), v * t) for t in tt])
        Gc = S.interp(ts[::2], Tc[::2], ts[1::2], max_gap=np.inf); okc = np.isfinite(Gc[:, 0, 0])
        e_p = float(np.abs(Gc[okc, :3, 3] - Tc[1::2][okc, :3, 3]).max()); e_r = float(np.abs(Gc[okc, :3, :3] - Tc[1::2][okc, :3, :3]).max())
        screw_p = float(np.abs(Gs[ok, :3, 3] - Ts[1::2][ok, :3, 3]).max())
        I2 = dict(max_pos_m=e_p, max_rot=e_r, PASS=bool(e_p < 1e-9 and e_r < 1e-9), screw_max_pos_m=screw_p)
        mid = {k: midpoint(ts, T, k) for k in KS}
        mid_slope = {f"{a}-{b}": dict(pos=slope(mid[a][0], mid[b][0]), rot=slope(mid[a][1], mid[b][1])) for a, b in zip(KS, KS[1:])}
        res.update(I1=I1, I2=I2, mid=dict(median_mm_deg={str(k): v for k, v in mid.items()}, slopes=mid_slope),
                   native_midpoint_extrapolated=dict(mm=mid[2][0] / 2 ** mid_slope["2-4"]["pos"], deg=mid[2][1] / 2 ** mid_slope["2-4"]["rot"]),
                   PASS=bool(I1["PASS"] and I2["PASS"]))
        rec.extra["PASS"] = res["PASS"]; (out / "interp.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
