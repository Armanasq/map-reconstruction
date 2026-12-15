"""Chapter 8, the D1 failure revisited: the initial velocity from the inertial data before each start.

    python -m labs.ch08.fix_velocity IMU_RUN_DIR OUT_DIR [--smoke]

D1 failed because each integration started from a velocity differentiated from the reference positions, good to only a
few cm/s (labs/ch08/imu.py, History). Visual-inertial systems do not differentiate positions. They take two known
positions a time T apart and the preintegrated IMU motion between them, and solve for the velocity (Forster et al.,
2017, the preintegrated position and velocity increments; the same linear alignment initialises VINS-Mono,
Qin et al., 2018, Sec. V). With the attitude from the reference at s0 - T and biases removed:

    p(s0) = p(s0 - T) + v(s0 - T) T + dP,     v(s0) = v(s0 - T) + dV,

where dP and dV integrate R (a - b_a) - g from rest over [s0 - T, s0]. Only data before s0 are used, so the window
that D1 scores is not touched. T = 1 s, fixed before running.

Criteria, written before running:
 D1 (unchanged) median position error slope between 1.5 and 3.5 over 2 to 10 s, same starts, horizons and biases as
    imu.py (time offset and sequence-mean biases read from IMU_RUN_DIR/imu.json)
 V0 (a known answer, hand calculation) on a synthetic constant-acceleration track sampled at 400 Hz, the estimator
    returns the true v(s0) to 1e-6 m/s (tests/test_ch08_fix.py)
SMOKE (--smoke): the first 120 s and 5 starts, as imu.py.
Writes fix_velocity.json.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from recon3d import se3, spires
from recon3d.runrec import RunRecord

G = 9.81


def integrate(t, acc, gyr, k0, k1, R, p, v, ca, cg):
    """Strapdown integration over IMU samples k0..k1-1 (as imu.py)."""
    for j in range(k0, k1):
        h_ = t[j + 1] - t[j]; a = R @ (acc[j] - ca) - [0, 0, G]
        p = p + v * h_ + 0.5 * a * h_ * h_; v = v + a * h_; R = R @ se3.exp_so3((gyr[j] - cg) * h_)
    return R, p, v


def velocity_from_window(t, acc, gyr, ka, kb, R_a, p_a, p_b, ca, cg):
    """v at sample kb from positions at ka and kb and the IMU between them."""
    T = t[kb] - t[ka]; _, dP, dV = integrate(t, acc, gyr, ka, kb, R_a, np.zeros(3), np.zeros(3), ca, cg)
    v_a = (p_b - p_a - dP) / T
    return v_a + dV


def main(imu_dir, out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); seq = spires.seq_dir("kb04")
    ref = json.loads((Path(imu_dir) / ("smoke" if smoke else "full") / "imu.json").read_text())
    delta = ref["time_offset_s"]; bg, ba = np.array(ref["bias"]["gyro_mean"]), np.array(ref["bias"]["acc_mean"])
    with RunRecord(out, dict(window_s=1.0, starts=5 if smoke else 60, smoke=smoke, imu_run=str(imu_dir)), [seq / "raw/imu.csv", seq / "processed/trajectory/gt-tum.txt"]) as rec:
        d = np.loadtxt(seq / "raw/imu.csv", delimiter=",", skiprows=1); t = d[:, 0] + d[:, 1] * 1e-9; acc, gyr = d[:, 2:5], d[:, 5:8]
        ts, T = spires.tum(seq / "processed/trajectory/gt-tum.txt")
        t0, t1 = max(t[0], ts[0]) + 1, min(t[-1], ts[-1]) - 1
        if smoke:
            t1 = t0 + 120
        k = (t >= t0 - 1) & (t <= t1 + 1); t, acc, gyr = t[k], acc[k], gyr[k]
        g20 = np.arange(t0, t1, 0.05); P = spires.interp(ts, T, g20); R_WB = P[:, :3, :3]
        R_BI, t_BI = spires.T_BASE_IMU[:3, :3], spires.T_BASE_IMU[:3, 3]
        p_raw = P[:, :3, 3] + np.einsum("nij,j->ni", R_WB, t_BI); p_I = gaussian_filter1d(p_raw, 2, axis=0); R_WI = R_WB @ R_BI
        v_W = np.gradient(p_I, 0.05, axis=0)
        starts = np.linspace(g20[0] + 5, g20[-1] - 15, 5 if smoke else 60); horizons = [1, 2, 5, 10]; steps = np.arange(1, 201) * 0.05
        drift, dv_ref = [], []
        for s0 in starts:
            i0 = int(np.searchsorted(g20, s0)); s0 = g20[i0]; ia = i0 - 20
            ka, kb = int(np.searchsorted(t, g20[ia] + delta)), int(np.searchsorted(t, s0 + delta))
            v0 = velocity_from_window(t, acc, gyr, ka, kb, R_WI[ia], p_I[ia], p_I[i0], ba, bg); dv_ref.append(float(np.linalg.norm(v0 - v_W[i0])))
            R, p, v = R_WI[i0].copy(), p_I[i0].copy(), v0; k0 = kb; E = []
            for n, h in enumerate(steps, 1):
                k1 = int(np.searchsorted(t, s0 + delta + h)); R, p, v = integrate(t, acc, gyr, k0, k1, R, p, v, ba, bg); k0 = k1
                E.append(p - p_I[i0 + n])
            E = np.array(E); drift.append([float(np.linalg.norm(E[int(round(h / 0.05)) - 1])) for h in horizons])
        med = np.median(np.array(drift), 0).tolist(); slope = float(np.polyfit(np.log(horizons[1:]), np.log(med[1:]), 1)[0])
        res = dict(median_m=med, horizons_s=horizons, slope_2_10s=slope, published_slope=ref["D1"]["slope_2_10s"],
                   published_median_m=ref["D1"]["median_m"]["corrected"], v0_vs_differentiated_median_m_s=float(np.median(dv_ref)))
        res["D1"] = bool(1.5 <= slope <= 3.5); res["PASS"] = res["D1"]; rec.extra["PASS"] = res["PASS"]
        (out / "fix_velocity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--smoke" in sys.argv)
