"""Chapter 8: is the gyroscope's wandering y axis a bias, or is it an axis that points slightly the wrong way?

    python -m labs.ch08.diag_axes OUT_DIR [--smoke]

After the mean bias is taken off, the gyroscope's y axis still differs from the trajectory by about 0.3 mrad/s from minute to
minute. A bias does that, and so does a sensor turned by a small angle against the axes it is read in, because it then
sees a part of every turn about the vertical. The two differ in what the residual follows.

Written before the full run.
A1 (known answer): with the measured rates replaced by the ideal ones turned by 0.27 degrees about x, the slope of the y residual
   against the yaw rate comes back as 0.27 degrees within 0.01.
A2: the axis explains the wandering if the slopes of the two halves of the walk agree within three standard errors and the
   regression takes away more than half of the variance of the minute means.
A3: if the axis matters for ten seconds of integration, correcting it with the angle fitted on the OTHER half of the walk lowers
   the median error of the 60 starts at 10 s, and lowers it for at least 38 of them (a sign test at 5 %).
Also written: the RMS rate of the quietest second, the median 3-D distance that white noise alone gives, and how much of
the Earth's horizontal rotation the mean bias holds. Smoke: 4 minutes of the walk. Writes diag_axes.json.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from recon3d import spires as SP
from recon3d.imu import G, add_up, perfect_readings, small_changes, smooth_at, start_velocity

STEP, LATE, NG, NA = 0.05, -0.001, 2.26e-4, 1.10e-3          # s, s (the IMU's clock, Section 9.2), imu.yaml


def noise_median(t, n=400_000):
    """Median distance from white noise alone: two horizontal axes with both noises, the vertical one with the accelerometer's."""
    z = np.random.default_rng(0).normal(size=(n, 3)); s = [np.sqrt(NA ** 2 * t ** 3 / 3 + G ** 2 * NG ** 2 * t ** 5 / 20)] * 2 + [NA * np.sqrt(t ** 3 / 3)]
    return float(np.median(np.linalg.norm(z * s, axis=1)))


def main(out, smoke=False):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True)
    t, acc, gyr = SP.imu("kb04"); ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    a, z = max(t[0], ts[0]) + 1, min(t[-1], ts[-1]) - 1; z = a + 240 if smoke else z
    grid = np.arange(a, z, STEP); P = SP.interp(ts, T, grid); BI = SP.T_BASE_IMU; R = P[:, :3, :3] @ BI[:3, :3]
    p = gaussian_filter1d(P[:, :3, 3] + P[:, :3, :3] @ BI[:3, 3], 2, axis=0)
    (tf, F), (tw, W) = perfect_readings(grid, R, p, STEP); W = gaussian_filter1d(W, 2, axis=0)
    read = lambda s=0.0: smooth_at(t, gyr, 0.1, tw + s); g = read(); db = (read(0.005) - read(-0.005)) / 0.01; ba = (smooth_at(t, acc, 0.1, tf) - F)[10:-10].mean(0)

    def line(left, blocks, sel=slice(None)):
        """Slope of the y residual on the yaw rate, both as block means."""
        x = np.array([b.mean() for b in np.array_split(W[sel, 2], blocks)]); y = np.array([b.mean() for b in np.array_split(left[sel, 1], blocks)])
        A = np.c_[x, np.ones(len(x))]; c, *_ = np.linalg.lstsq(A, y, rcond=None); r = y - A @ c
        return dict(slope_deg=float(np.degrees(c[0])), se_deg=float(np.degrees(np.sqrt(r @ r / (len(x) - 2) * np.linalg.inv(A.T @ A)[0, 0]))),
                    sd_before_mrad_s=float(1e3 * y.std(ddof=1)), sd_after_mrad_s=float(1e3 * r.std(ddof=1)), corr=float(np.corrcoef(x, y)[0, 1]))

    ang = np.radians(0.27); turned = W @ np.array([[1, 0, 0], [0, np.cos(ang), -np.sin(ang)], [0, np.sin(ang), np.cos(ang)]]).T
    A1 = line(turned - W, 11); left = g - W; half = len(tw) // 2; h1, h2 = line(left, 11, slice(None, half)), line(left, 11, slice(half, None))
    full = {n: line(left, n) for n in ((4, 8) if smoke else (11, 22, 44))}; one = full[min(full)]
    res = dict(A1=dict(slope_deg=A1["slope_deg"], PASS=bool(abs(abs(A1["slope_deg"]) - 0.27) < 0.01)), blocks=full, halves=[h1, h2],
               A2=bool(abs(h1["slope_deg"] - h2["slope_deg"]) < 3 * np.hypot(h1["se_deg"], h2["se_deg"]) and one["sd_after_mrad_s"] ** 2 < 0.5 * one["sd_before_mrad_s"] ** 2),
               rotation_fit_deg=np.degrees(small_changes(W, g, db)[:3]).tolist())

    # ten seconds from 60 starts, everything about the axes and the bias learnt on the other half of the walk
    j = np.searchsorted(grid, np.linspace(grid[0] + 5, grid[-1] - 15, 12 if smoke else 60)); dt = np.diff(t); at = lambda i: np.searchsorted(t, grid[i] + LATE)

    def run(gy, jj):
        def cut(s, e):
            i = s + np.arange((e - s).max())[:, None]; return acc[i] - ba, gy[i], np.where(i < e, dt[i], 0.0)
        s = at(jj); v = start_velocity(R[jj - 20], p[jj - 20], p[jj], *cut(at(jj - 20), s)); path = add_up(R[jj], v, p[jj], *cut(s, at(jj + 200)))[2]
        return np.array([np.linalg.norm(path[at(jj + n) - s - 1, np.arange(len(jj))] - p[jj + n], axis=1) for n in (20, 40, 100, 200)])

    err = {}
    for name, use in (("bias only", [0, 0, 0]), ("axis about x and y", [1, 1, 0]), ("axis about x, y and z", [1, 1, 1])):
        parts = []
        for fit, jj in ((slice(half, None), j[grid[j] < tw[half]]), (slice(None, half), j[grid[j] >= tw[half]])):
            e = small_changes(W[fit], g[fit], db[fit])[:3] * use; gy = gyr + np.cross(e, gyr); parts.append(run(gy - (smooth_at(t, gy, 0.1, tw[fit]) - W[fit]).mean(0), jj))
        err[name] = np.concatenate(parts, 1)
    base = err["bias only"][3]
    res["integration"] = {k: dict(median_m_1_2_5_10s=np.median(v, 1).tolist(), starts_better_at_10s=int((v[3] < base).sum()), starts=len(base)) for k, v in err.items()}
    x = res["integration"]["axis about x and y"]; res["A3"] = bool(np.median(err["axis about x and y"][3]) < np.median(base) and x["starts_better_at_10s"] >= 38) if not smoke else None

    k = (t > grid[0]) & (t < grid[-1]); q = gyr[k] - left.mean(0); n = 400; m = np.add.reduceat(np.sum(q ** 2, 1), np.arange(0, len(q) - n, n // 4))[:-1]; rms = np.sqrt(np.convolve(m, np.ones(4), "valid") / n)
    res["quietest_second_rad_s"] = float(rms.min()); res["noise_rad_s"] = float(NG * np.sqrt(400) * np.sqrt(3))
    res["noise_median_3d_m"] = {s: noise_median(s) for s in (1, 2, 5, 10)}
    north = R[:, 0]; keep = north.mean(0); res["earth"] = dict(share_in_mean_bias=float(np.linalg.norm(keep)), left_after_10s_cm=float(np.median(np.linalg.norm(north - keep, axis=1)) * 100 * G * 4.5e-5 * 1000 / 6))
    (out / "diag_axes.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
    if not res["A1"]["PASS"]:
        raise SystemExit("A1 failed")


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
