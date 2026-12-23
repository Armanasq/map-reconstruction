"""Chapter 9: can one turn and one shift of the camera unit together explain the nine minima of the rotation scans?

    python -m labs.ch09.diag_shift results/ch09/diag_p2/diag_p2.json OUT_DIR

diag_p2.py gives the best angle about each axis of each camera, for edge returns nearer and farther than 6 m. A turn of the
unit moves both by the same angle, a shift by shift / range. With opposite signs they cancel near and show far, which is
the pattern of the minima, so the two have to be fitted together. Weighted least squares on the minima, with standard
errors from their 95 % intervals (at least 0.04 degrees, the step of the scan being 0.05) and ranges of 4 and 10 m, which are
assumed. Known answer: minima made from a turn and a shift come back to 1e-9. Writes diag_shift.json.
"""
import json, sys
from pathlib import Path
import numpy as np
from recon3d import spires as SP

RANGE = dict(near=4.0, far=10.0)
R = [SP.T_CAM_LIDAR[c][:3, :3] @ SP.T_BASE_LIDAR[:3, :3].T for c in range(3)]


def rows(d, axes):
    A, y, s = [], [], []
    for band, r in RANGE.items():
        for c in range(3):
            for a in range(axes):
                m = d[f"cam{c}"][band]["xyz"[a]]; row = np.zeros(6); row[:3] = R[c][a]      # turn of the unit, deg, about the base's axes
                per_cm = np.degrees(0.01 / r)                                              # a shift of 1 cm, seen as an angle
                row[3:] = {0: -per_cm * R[c][1], 1: per_cm * R[c][0], 2: np.zeros(3)}[a]
                A.append(row); y.append(m["best"]); s.append(max((m["ci95"][1] - m["ci95"][0]) / 3.92, 0.04))
    return np.array(A), np.array(y), np.array(s)


def fit(A, y, s, cols):
    x = np.linalg.lstsq(A[:, cols] / s[:, None], y / s, rcond=None)[0]; return x, float(np.sum(((A[:, cols] @ x - y) / s) ** 2))


def main(path, out):
    d = json.loads(Path(path).read_text()); out = Path(out); out.mkdir(parents=True, exist_ok=True); res = dict(ranges_m=RANGE)
    for name, axes in (("pitch_and_yaw", 2), ("with_roll", 3)):
        A, y, s = rows(d, axes); true = np.array([0.1, -0.2, 0.15, 1.0, -0.5, 0.7]); assert np.abs(fit(A, A @ true, s, list(range(6)))[0] - true).max() < 1e-9
        r = dict(values=len(y), none=float(np.sum((y / s) ** 2)))
        for model, cols in (("turn", [0, 1, 2]), ("shift", [3, 4, 5]), ("both", [0, 1, 2, 3, 4, 5])):
            x, chi2 = fit(A, y, s, cols); r[model] = dict(chi2=chi2, dof=len(y) - len(cols), fit=x.round(3).tolist())
        res[name] = r
    (out / "diag_shift.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
