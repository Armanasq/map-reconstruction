"""Chapter 8 lab: the inertial measurements of Keble College 04 against the reference trajectory.

    python -m labs.ch08.imu OUT_DIR [--smoke]

raw/imu.csv: 400 Hz, accelerometer (m/s^2) and gyroscope (rad/s) in the IMU frame I. The reference trajectory gives the
pose of the body frame B (gt-tum.txt). The calibration of the official dataset tools gives T_BI (recon3d.spires.
T_BASE_IMU, from T_cam0_imu and T_cam0_lidar). The sequence has no stationary segment (reported under "motion": the
longest stretch under 2 cm/s and 0.02 rad/s), so bias and noise are measured against the motion the trajectory describes, not from a still sensor.

Reference signals, on a uniform 20 Hz grid (slerp of the trajectory): body angular velocity from consecutive rotations,
and specific force at the IMU, f = R_WI^T (a_W + g z), from the twice-differentiated IMU position p_WB + R_WB t_BI.
Both sides are low-passed with the same Gaussian (sd 0.1 s) before they are compared.

Checks, written before running:
 X1 (calibration) the rotation R_IB fitted to the gyro and the reference angular velocity (Kabsch) is within 1 deg of
    the calibration's R_IB.
 N1 (datasheet) the white-noise densities from robust second differences of the raw 400 Hz samples,
    sigma = 1.4826 MAD(d2) / sqrt(6), density = sigma / sqrt(400 Hz), are within a factor of 3 of the calibration file's
    imu.yaml (gyroscope 2.26e-4 rad/s/sqrt(Hz), accelerometer 1.10e-3 m/s^2/sqrt(Hz)), both above and below.
 D1 (physics) pure integration from reference initial conditions, with the sequence-mean biases removed, drifts with
    a median position error whose log-log slope against time over 2 to 10 s lies between 1.5 and 3.5: t^2 for a
    constant acceleration error or an initial attitude error, t^3 for a gyro bias.
Reported: time offset between IMU and trajectory (cross-correlation of |omega|, +-0.2 s); gyro and accelerometer bias,
mean and spread over 60 s windows; Allan deviation of the gyro residual; drift at 1, 2, 5, 10 s with and without the
bias correction; the drift predicted from white noise alone with the imu.yaml densities. Added after the smoke run's
D1 failure, as a test of its cause: the drift after removing, per start, the initial-velocity error that best fits the
first second (position error is linear in the initial velocity, so no re-integration is needed).
SMOKE (--smoke): the first 120 s and 5 integration starts.

History of the smoke run. D1 first failed (slope 1.29) with 11 cm of error already at 1 s. A probe found the error
jumping from 2-7 mm at 0.1 s to 6 cm at 0.2 s and then staying flat, which no physical error does. The reference
position was looked up with searchsorted(g20, s0 + h): at 1.7e9 s, s0 + h can exceed the grid value by a rounding error
and select the sample 0.05 s later, 6 cm away at walking speed. Fixed with an integer offset. Smoothing of the initial
velocity was tested as a cause first and ruled out (same drift with unsmoothed velocity).
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from recon3d import se3, spires
from recon3d.runrec import RunRecord

G = 9.81
GYRO_ND, ACC_ND = 2.2632861789099884e-4, 1.1002607647952406e-3          # calibration/imu.yaml


def kabsch(a, b):
    """R minimising sum |a_i - R b_i|^2."""
    U, _, Vt = np.linalg.svd(a.T @ b); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); return U @ D @ Vt


def angle(R):
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec())))


def allan(x, dt, taus):
    out = []
    for tau in taus:
        m = int(round(tau / dt)); n = len(x) // m
        if n < 3:
            break
        y = x[:n * m].reshape(n, m, -1).mean(1); out.append((tau, float(np.sqrt(0.5 * np.mean(np.diff(y, axis=0) ** 2, axis=0)).mean())))
    return out


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); seq = spires.seq_dir("kb04")
    with RunRecord(out, dict(lowpass_sd_s=0.1, g=G, starts=5 if smoke else 60, smoke=smoke), [seq / "raw/imu.csv", seq / "processed/trajectory/gt-tum.txt"]) as rec:
        d = np.loadtxt(seq / "raw/imu.csv", delimiter=",", skiprows=1); t = d[:, 0] + d[:, 1] * 1e-9; acc, gyr = d[:, 2:5], d[:, 5:8]
        ts, T = spires.tum(seq / "processed/trajectory/gt-tum.txt")
        t0, t1 = max(t[0], ts[0]) + 1, min(t[-1], ts[-1]) - 1
        if smoke:
            t1 = t0 + 120
        k = (t >= t0 - 1) & (t <= t1 + 1); t, acc, gyr = t[k], acc[k], gyr[k]; dt = float(np.median(np.diff(t)))
        g20 = np.arange(t0, t1, 0.05); P = spires.interp(ts, T, g20); R_WB = P[:, :3, :3]
        R_BI, t_BI = spires.T_BASE_IMU[:3, :3], spires.T_BASE_IMU[:3, 3]
        # reference body angular velocity at the midpoints, and IMU low-passed to the same band
        w_B = np.array([se3.log_so3(R_WB[i].T @ R_WB[i + 1]) for i in range(len(g20) - 1)]) / 0.05; tm = g20[:-1] + 0.025
        w_B = gaussian_filter1d(w_B, 2, axis=0)
        gl = gaussian_filter1d(gyr, 0.1 / dt, axis=0); al = gaussian_filter1d(acc, 0.1 / dt, axis=0)
        at = lambda x, tq: np.stack([np.interp(tq, t, x[:, j]) for j in range(3)], 1)
        # time offset: |omega| of IMU shifted by delta against the reference
        nb = np.linalg.norm(w_B, axis=1); deltas = np.arange(-0.2, 0.2001, 0.001)
        cc = [np.corrcoef(np.linalg.norm(at(gl, tm + dd), axis=1), nb)[0, 1] for dd in deltas]; delta = float(deltas[int(np.argmax(cc))])
        wi = at(gl, tm + delta)
        R_IB_fit = kabsch(wi, w_B); X1 = dict(angle_deg=angle(R_IB_fit @ R_BI), PASS=bool(angle(R_IB_fit @ R_BI) < 1.0))
        rg = wi - w_B @ R_BI                                                     # rows: R_IB w_B = (R_BI^T w_B) = w_B @ R_BI
        # specific force at the IMU
        p_raw = P[:, :3, 3] + np.einsum("nij,j->ni", R_WB, t_BI); p_I = gaussian_filter1d(p_raw, 2, axis=0)
        a_W = np.gradient(np.gradient(p_I, 0.05, axis=0), 0.05, axis=0)
        R_WI = R_WB @ R_BI; f_I = np.einsum("nji,nj->ni", R_WI, a_W + [0, 0, G])
        ra = at(al, g20 + delta) - f_I
        sl = slice(10, -10)
        win = lambda r, tt: [r[(tt >= a) & (tt < a + 60)].mean(0).tolist() for a in np.arange(tt[0], tt[-1] - 60, 60)]
        bias = dict(gyro_mean=rg[sl].mean(0).tolist(), gyro_windows=win(rg, tm), acc_mean=ra[sl].mean(0).tolist(), acc_windows=win(ra, g20),
                    gyro_residual_rms=float(np.sqrt((rg[sl] ** 2).mean())), acc_residual_rms=float(np.sqrt((ra[sl] ** 2).mean())))
        nd = lambda x: (1.4826 * np.median(np.abs(np.diff(x, 2, axis=0) - np.median(np.diff(x, 2, axis=0), 0)), 0) / np.sqrt(6) * np.sqrt(dt)).tolist()
        ng, na = nd(gyr), nd(acc)
        rat = [v / GYRO_ND for v in ng] + [v / ACC_ND for v in na]
        N1 = dict(gyro=ng, acc=na, ratio_to_yaml=rat, PASS=bool(all(1 / 3 <= r <= 3 for r in rat)))
        ad = allan(rg, 0.05, [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100])
        # pure integration from reference initial conditions
        v_W = np.gradient(p_I, 0.05, axis=0)
        # is there a still segment? longest run of 20 Hz samples with speed < 2 cm/s and |omega| < 0.02 rad/s
        sp = np.linalg.norm(v_W[:-1], axis=1); quiet = (sp < 0.02) & (nb < 0.02); run = best = 0
        for q in quiet:
            run = run + 1 if q else 0; best = max(best, run)
        motion = dict(speed_min_m_s=float(sp.min()), speed_median_m_s=float(np.median(sp)), longest_still_s=best * 0.05,
                      velocity_smoothed_vs_unsmoothed_median_m_s=float(np.median(np.linalg.norm(v_W - np.gradient(p_raw, 0.05, axis=0), axis=1))))
        starts = np.linspace(g20[0] + 5, g20[-1] - 15, 5 if smoke else 60); horizons = [1, 2, 5, 10]
        bg, ba = np.array(bias["gyro_mean"]), np.array(bias["acc_mean"]); drift = {"corrected": [], "raw": [], "velocity_fitted": []}
        steps = np.arange(1, 201) * 0.05
        for s0 in starts:
            i0 = int(np.searchsorted(g20, s0)); s0 = g20[i0]
            for mode, (cg, ca) in (("corrected", (bg, ba)), ("raw", (0 * bg, 0 * ba))):
                R = R_WI[i0].copy(); p = p_I[i0].copy(); v = v_W[i0].copy(); k0 = int(np.searchsorted(t, s0 + delta)); E = []
                for n, h in enumerate(steps, 1):
                    k1 = int(np.searchsorted(t, s0 + delta + h))
                    for j in range(k0, k1):
                        h_ = t[j + 1] - t[j]; a = R @ (acc[j] - ca) - [0, 0, G]
                        p = p + v * h_ + 0.5 * a * h_ * h_; v = v + a * h_; R = R @ se3.exp_so3((gyr[j] - cg) * h_)
                    k0 = k1; E.append(p - p_I[i0 + n])
                E = np.array(E); drift[mode].append([float(np.linalg.norm(E[int(round(h / 0.05)) - 1])) for h in horizons])
                if mode == "corrected":                                          # position error is linear in the initial velocity
                    f = steps <= 1; dv = -(steps[f, None] * E[f]).sum(0) / (steps[f] ** 2).sum(); E2 = E + steps[:, None] * dv
                    drift["velocity_fitted"].append([float(np.linalg.norm(E2[int(round(h / 0.05)) - 1])) for h in horizons])
        med = {m: np.median(np.array(v), 0).tolist() for m, v in drift.items()}
        slope = float(np.polyfit(np.log(horizons[1:]), np.log(med["corrected"][1:]), 1)[0])
        slope_v = float(np.polyfit(np.log(horizons[1:]), np.log(med["velocity_fitted"][1:]), 1)[0])
        D1 = dict(median_m=med, slope_2_10s=slope, slope_2_10s_velocity_fitted=slope_v, PASS=bool(1.5 <= slope <= 3.5))
        pred = {h: float(np.hypot(ACC_ND * h ** 1.5 / np.sqrt(3), G * GYRO_ND * h ** 2.5 / np.sqrt(20))) for h in horizons}
        res = dict(seconds=float(t1 - t0), imu_rate_hz=1 / dt, time_offset_s=delta, corr_peak=float(max(cc)), R_IB_fit_vs_calibration_deg=X1["angle_deg"],
                   motion=motion, bias=bias, allan_gyro_residual=ad, white_noise_prediction_m=pred, X1=X1, N1=N1, D1=D1)
        res["PASS"] = bool(X1["PASS"] and N1["PASS"] and D1["PASS"]); rec.extra["PASS"] = res["PASS"]
        (out / "imu.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "bias"}, indent=1)); print(json.dumps({k: v for k, v in bias.items() if "windows" not in k}))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
