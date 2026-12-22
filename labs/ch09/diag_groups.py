"""Chapter 9, fifth cause test for P2: do the cameras ask for an azimuth correction of the LiDAR that depends on the laser?

    WORKERS=n python -W error -m labs.ch09.diag_groups OUT_JSON [N_IMAGES_PER_CAMERA]        (CH09_TURN=1: with the correction below)

The roll minima of P2 are positive on all three cameras (+0.15, +0.30, +0.15 deg). A camera's roll cannot be told from a LiDAR
azimuth error that grows with elevation: a point at elevation e moves sideways by roll x e. So each return is turned about the
LiDAR's own vertical axis by -1 to 1 deg before it goes into the image, and scored as in project.py, separately for four groups
of 16 lasers (their mean elevations are about -40, -11, 11 and 40 deg). 400 bootstrap resamples of the images.

Rule, written before running, on s_c = the slope of the best azimuth against the group's elevation, per camera (deg per deg,
which reads as a roll in radians, times 57.3 a roll in degrees):
 H_lidar supported if s_c has the same sign on all three cameras and its mean, as a roll, is at least 0.10 deg and 3 standard
 errors from zero; refuted if the mean is within 0.05 deg of zero or the signs differ; undecided otherwise.
Result on 480 images per camera: supported, -0.215 +- 0.011 deg; the best azimuth falls from about +0.07 deg for the lowest lasers to
-0.22 deg for the highest on every camera. That is the head's turn during the firing sequence (0 to -0.48 deg), up to a constant.
Removal test, rule written before running: turned() adds rate x (dt_k - dt_0) to each return's azimuth, with the nominal rate and the
manual's firing times, nothing fitted. If the ignored delay is the cause, |mean roll| falls below 0.05 deg, and P2 repeated with the
correction (project.py, CH09_TURN=1, criterion unchanged) passes on cam1's roll.
Result: both held (+0.025 deg; cam1's roll 0.30 -> 0.10 deg; P2 as a whole still fails, on cam0's pitch, -0.30 deg). And the explanation is
wrong all the same. diag_map.py asks the survey: with the turn added, walls come out 13 to 15 % less sharp, and the best share of the turn
to add is -0.1, that is none. The recorded azimuths are right. What the three cameras see is a twist of the edge score that this correction
happens to cancel; its source is open. A correction that removes a symptom is not yet its cause.
History: the first smoke run asked for 50 edge returns per image and group, as project.py does per image, and too few images were left. Returns
are now pooled over the images, and only those that stay in the image at every angle count, so that no angle is favoured.
"""
import io, json, os, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from labs.ch06.firing import DT, ELEV
from labs.ch09.project import ANG, CAP, distance_map, edge_returns
from recon3d.camera import Fisheye
from recon3d.pcd import xyz
from recon3d.spires import ROOT, Sweeps, T_BASE_LIDAR, T_CAM_LIDAR, interp, seq_dir, tum

Q = {}; CORRECT = os.environ.get("CH09_TURN") == "1"


def start():
    Q.update(z=zipfile.ZipFile(seq_dir("kb04") / "raw/images.zip"), S=Sweeps("kb04"), T=tum(seq_dir("kb04") / "processed/trajectory/gt-tum.txt"),
             cam=[Fisheye.from_yaml(ROOT / f"calibration/cam{c}.yaml") for c in range(3)])


RATE = -3600.0                                                             # deg/s: 10 turns a second, clockwise from above


def turned(p, ring):
    """Returns with the head's turn between the start of the round and the laser's own firing added to their azimuth."""
    a = np.radians(RATE * (DT[ring] - DT[0]) * 1e-6); c, s = np.cos(a), np.sin(a)
    return np.c_[c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1], p[:, 2]]


def image(job):
    from PIL import Image
    c, n = job; ts, T = Q["T"]; S = Q["S"]; ti = float(Path(n).stem); P, R, t = [], [], []
    for j in np.argsort(np.abs(S.t - ti))[:3]:
        a = S[int(j)]; e, _ = edge_returns(a); s = a["timestamp"][e].astype(np.float64); k = np.abs(s - ti) <= 0.05
        P.append(xyz(a)[e[k]]); R.append(a["ring"][e[k]].astype(int)); t.append(s[k])
    P, R, t = map(np.concatenate, (P, R, t)); P = turned(P, R) if CORRECT else P; G = interp(ts, T, t) @ T_BASE_LIDAR; C = T_CAM_LIDAR[c] @ np.linalg.inv(T_BASE_LIDAR) @ np.linalg.inv(interp(ts, T, [ti])[0])
    M = C @ G; ok = np.isfinite(M[:, 0, 0]); P, R, M = P[ok], R[ok], M[ok]
    im = np.asarray(Image.open(io.BytesIO(Q["z"].read(n))).convert("RGB"), float) / 255; D = np.minimum(distance_map(im @ [0.299, 0.587, 0.114]), CAP); V, inside = [], np.ones(len(P), bool)
    for d in ANG:
        X = np.einsum("nij,nj->ni", M[:, :3, :3], P @ Rotation.from_euler("z", d, degrees=True).as_matrix().T) + M[:, :3, 3]; f = X[:, 2] > 0.2; X[~f] = [0, 0, 1]
        uv = np.round(Q["cam"][c].project(X)).astype(int); f &= (uv[:, 0] >= 0) & (uv[:, 0] < D.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < D.shape[0]); inside &= f
        V.append(D[np.clip(uv[:, 1], 0, D.shape[0] - 1), np.clip(uv[:, 0], 0, D.shape[1] - 1)])
    V = np.array(V)                                                       # angle x return; only returns that stay in the image at every angle
    return c, np.array([np.r_[V[:, inside & (R // 16 == g)].sum(1), (inside & (R // 16 == g)).sum()] for g in range(4)])


def main(out, N):
    start(); ts = Q["T"][0]; names = sorted(n for n in Q["z"].namelist() if n.endswith(".jpg")); jobs = []
    for c in range(3):
        mine = [n for n in names if n.startswith(f"cam{c}/") and ts[0] + 1 < float(Path(n).stem) < ts[-1] - 1]; jobs += [(c, mine[i]) for i in np.linspace(0, len(mine) - 1, N).astype(int)]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8")), initializer=start) as p:
        got = list(p.map(image, jobs, chunksize=4))
    el = np.array([ELEV[g * 16:(g + 1) * 16].mean() for g in range(4)]); rng = np.random.default_rng(9); res = dict(elevation_deg=el.tolist(), cameras={}); slope = []

    def best(L):
        """Minimum of the mean curve by a parabola through the lowest point and its neighbours at 0.15 deg."""
        m = L[:, :-1].sum(0) / L[:, -1].sum(); i = int(np.clip(np.argmin(m), 3, len(m) - 4)); a, b, c = m[i - 3], m[i], m[i + 3]; q = a - 2 * b + c
        return float(ANG[i] + (0.15 * 0.5 * (a - c) / q if q > 0 else 0))
    for c in range(3):
        L = [np.array([o[g] for k, o in got if k == c and o[g, -1] > 0]) for g in range(4)]; use = [g for g in range(4) if len(L[g]) >= 5 and L[g][:, -1].sum() >= 300]
        b = [best(L[g]) for g in use]; B = np.array([[best(L[g][rng.integers(0, len(L[g]), len(L[g]))]) for g in use] for _ in range(400)]); se = B.std(0)
        W = 1 / se ** 2; e = el[use]; f = lambda y: float((W * (e - np.average(e, weights=W)) * y).sum() / (W * (e - np.average(e, weights=W)) ** 2).sum())
        s, ss = f(np.array(b)), float(np.std([f(y) for y in B])); slope.append((s, ss)); res["cameras"][f"cam{c}"] = dict(groups=use, images=[len(L[g]) for g in use], returns=[int(L[g][:, -1].sum()) for g in use], best_azimuth_deg=b, se_deg=se.tolist(), as_roll_deg=57.2958 * s, as_roll_se_deg=57.2958 * ss)
        print(f"cam{c}", {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in res["cameras"][f"cam{c}"].items()})
    s, e = np.array(slope).T * 57.2958; w = 1 / e ** 2; m, se = float(np.average(s, weights=w)), float(1 / np.sqrt(w.sum()))
    res.update(mean_roll_deg=m, mean_roll_se_deg=se, H_lidar="refuted" if abs(m) < 0.05 or len(set(np.sign(s))) > 1 else "supported" if abs(m) >= 0.10 and abs(m) >= 3 * se else "undecided")
    Path(out).write_text(json.dumps(res, indent=1)); print("mean, as a roll", round(m, 3), "+-", round(se, 3), "deg:", res["H_lidar"])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 120)
