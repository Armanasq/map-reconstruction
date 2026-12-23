"""The turn of the sensor between two visits to the same place, for the hands-on page of Chapter 26.

    python -W error -m labs.ch26.revisits OUT_DIR [--smoke]

Every fourth of the 166 pairs of places that Chapter 30 accepted (results/ch30/full/lio/loops.json) is registered with the course's
own code (Chapter 27: coarse, then icp). Each sweep is first turned back to its middle with the gyroscope. The registration gives the
turn in tilted sensor axes, so both sweeps are levelled with the accelerometer before the heading is read, by the definition of the page.
revisits.csv: time of the later visit (s), of the earlier visit (s), heading of the later minus heading of the earlier (rad, up to full
turns). revisits.json: the pairs, the quality of every registration, the checks. --smoke takes the first three pairs.

Until 23 December 2026 the page ran these lines itself. Checks, written before the first run of this file:
 K1 (known answer) a real sweep against a copy of itself turned by 40 degrees about the vertical, with its up direction turned along,
    gives 40 degrees to 0.05
 K2 every pair passes the gate of Chapter 27: overlap over 0.9, residual under 15 cm, least eigenvalue over 0.01, last step under 1e-3
 K3 (independent) the turns agree with the reference trajectory to 0.5 degrees (RMS). The reference judges and enters nothing
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from recon3d import spires as SP
from recon3d.cloud import thin
from recon3d.coarse import coarse
from recon3d.pcd import xyz
from recon3d.register import icp

R_LI = (np.linalg.inv(SP.T_BASE_LIDAR) @ SP.T_BASE_IMU)[:3, :3]      # IMU axes to LiDAR axes, from the calibration


def open_files():
    """Each worker opens the archive itself: processes that share one open file move each other's reading position."""
    global sweeps, t, omega, up
    sweeps = SP.Sweeps("kb04"); t, force, omega = SP.imu("kb04"); k = np.ones(int(1 / np.median(np.diff(t))) | 1); k /= k.sum()
    up = np.stack([np.convolve(force[:, c], k, "same") for c in range(3)], axis=1); up /= np.linalg.norm(up, axis=1, keepdims=True)


def sweep_at_middle(i):
    """Points (n, 3) as seen from the middle of the sweep, its time, the up direction in LiDAR axes."""
    a = sweeps[i]; a = a[~SP.dual_duplicate_mask(a)]; P = xyz(a); far = np.linalg.norm(P, axis=1); keep = (far > 1) & (far < 60)
    P, when = P[keep], a["timestamp"][keep].astype(float); middle = np.median(when)
    w = R_LI @ omega[(t > when.min()) & (t < when.max())].mean(axis=0)               # mean angular rate during this sweep
    return thin(Rotation.from_rotvec((when - middle)[:, None] * w).apply(P)), middle, R_LI @ up[np.argmin(np.abs(t - middle))]


def level(u):
    """The smallest rotation that makes u vertical."""
    v = np.cross(u, [0, 0, 1.0]); s = np.linalg.norm(v)
    return Rotation.from_rotvec(v / s * np.arctan2(s, u[2])).as_matrix()


def about_vertical(R):
    return np.arctan2(R[..., 1, 0] - R[..., 0, 1], R[..., 0, 0] + R[..., 1, 1])


def turn(P, u_p, Q, u_q):
    fit = icp(P, Q, coarse(P, Q)); return about_vertical(level(u_q) @ fit.T[:3, :3] @ level(u_p).T), fit


def revisit(pair):
    (P, t_p, u_p), (Q, t_q, u_q) = (sweep_at_middle(i) for i in pair); angle, fit = turn(P, u_p, Q, u_q)
    return t_p, t_q, angle, fit.overlap, fit.rms, fit.least, fit.step


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def main(out, smoke):
    out = Path(out) / "smoke" if smoke else Path(out); out.mkdir(parents=True, exist_ok=True)
    loops = json.loads(Path("results/ch30/full/lio/loops.json").read_text())["loops"]; pairs = [(d["a"], d["b"]) for d in loops][::4]
    pairs = pairs[:3] if smoke else pairs; open_files()
    P, _, u = sweep_at_middle(pairs[0][0]); L = level(u); R = L.T @ Rotation.from_euler("z", 40, degrees=True).as_matrix() @ L
    got = float(np.degrees(turn(P, u, P @ R.T, u)[0])); K1 = dict(turned_deg=40.0, found_deg=got, PASS=abs(got - 40) < 0.05); print("K1", K1, flush=True)
    with ProcessPoolExecutor(2, initializer=open_files) as pool:
        v = np.array(list(pool.map(revisit, pairs)))
    order = np.argsort(v[:, 0]); v = v[order]; pairs = [pairs[i] for i in order]
    good = (v[:, 3] > 0.9) & (v[:, 4] < 0.15) & (v[:, 5] > 0.01) & (v[:, 6] < 1e-3)
    K2 = dict(passed=int(good.sum()), of=len(v), least_overlap=float(v[:, 3].min()), largest_residual_m=float(v[:, 4].max()), least_eigenvalue=float(v[:, 5].min()), PASS=bool(good.all()))
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); psi = lambda x: about_vertical((SP.interp(ts, T, x) @ SP.T_BASE_IMU)[:, :3, :3])
    off = np.degrees(wrap(v[:, 2] - (psi(v[:, 0]) - psi(v[:, 1])))); K3 = dict(rms_deg=float(np.sqrt(np.mean(off**2))), largest_deg=float(np.abs(off).max())); K3["PASS"] = K3["rms_deg"] < 0.5
    np.savetxt(out / "revisits.csv", v[:, :3], fmt="%.17g", delimiter=",", header="later (s),earlier (s),turn (rad)", comments="")
    quality = [dict(pair=p, overlap=float(r[3]), residual_m=float(r[4]), least=float(r[5]), step=float(r[6]), minus_reference_deg=float(o)) for p, r, o in zip(pairs, v, off)]
    (out / "revisits.json").write_text(json.dumps(dict(K1=K1, K2=K2, K3=K3, PASS=bool(K1["PASS"] and K2["PASS"] and K3["PASS"]), revisits=quality), indent=1) + "\n"); print("K2", K2, "K3", K3)


if __name__ == "__main__":
    main(next(a for a in sys.argv[1:] if not a.startswith("--")), "--smoke" in sys.argv)
