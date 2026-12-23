"""Chapter 9: why does a planted delay come back 2 % too small in Section 9.2?

    python -m labs.ch09.diag_delay OUT_DIR

The page moves the IMU's clock by 7.3 ms and finds 98.1 % of it. If the first-order formula were the cause, the shortfall would
shrink with the size of the delay. If the two rates are smoothed by different amounts, it is the same share at every size, and
it disappears when the gyroscope goes through the steps of the trajectory: orientations at the times of the poses,
interpolation to the grid, differences, smoothing. Rule, written before the run: the smoothing is the cause if the
shares at 0.5, 2 and 7.3 ms agree within 0.3 % in the first way and are within 0.3 % of one in the second.
Writes diag_delay.json.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from recon3d import spires as SP
from recon3d.deskew import integrate
from recon3d.imu import perfect_readings, small_changes, smooth_at

STEP = 0.05


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); t, _, gyr = SP.imu("kb04"); ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    grid = np.arange(max(t[0], ts[0]) + 1, min(t[-1], ts[-1]) - 1, STEP); P = SP.interp(ts, T, grid); smooth = lambda w: gaussian_filter1d(w, 2, axis=0)
    _, (tw, W) = perfect_readings(grid, P[:, :3, :3] @ SP.T_BASE_IMU[:3, :3], P[:, :3, 3], STEP); W = smooth(W)
    tp = ts[np.isfinite(T[:, 0, 0]) & (ts > t[0] + 0.05) & (ts < t[-1] - 0.05)]

    def direct(moved, s):
        return smooth_at(t + moved, gyr, 0.1, tw + s)

    def same_steps(moved, s):
        R = np.tile(np.eye(4), (len(tp), 1, 1)); R[:, :3, :3] = integrate(t + moved, gyr)(np.clip(tp + s, t[0] + moved, t[-1] + moved)).as_matrix(); G = SP.interp(tp, R, grid)
        return smooth(perfect_readings(grid, G[:, :3, :3], G[:, :3, 3], STEP)[1][1])

    res = {}
    for name, read in (("direct", direct), ("same_steps", same_steps)):
        delay = lambda m: small_changes(W, read(m, 0.0), (read(m, 0.005) - read(m, -0.005)) / 0.01)[3]
        zero = delay(0.0); res[name] = dict(as_recorded_ms=1e3 * zero, share_found={str(1e3 * m): float((delay(m) - zero) / m) for m in (0.0005, 0.002, 0.0073)})
    a, b = (np.array(list(res[k]["share_found"].values())) for k in ("direct", "same_steps")); res["smoothing_is_the_cause"] = bool(np.ptp(a) < 0.003 and np.abs(b - 1).max() < 0.003)
    (out / "diag_delay.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
