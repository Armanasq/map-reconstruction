"""Chapter 28: LiDAR odometry on Keble College 04 without the reference trajectory.

    python -W error -m labs.ch28.odom OUT_DIR [--smoke] [--variant NAME]

Raw sweeps, identical dual-return copies removed, ranges 1-60 m. Nothing from the reference trajectory enters the
estimate except in the oracle variant, which is a labelled control. The reference is read afterwards to score.

The odometry (scan-to-map, point-to-plane):
 - pose X_i of the LiDAR at the sweep's median time t_i; predicted from the previous two (constant velocity)
 - de-skewing: a point at time tau is moved by exp(xi (tau - t_i)), xi the twist per second of the last motion
 - registration of the de-skewed sweep (0.5 m voxels) to a local map: Gauss-Newton on point-to-plane residuals,
   normals from the 8 nearest map points, Huber weights (delta 0.1 m), correspondences within 1 m, at most 30
   iterations, stop when the step is below 1e-4; matches, normals and plane points are re-found for the first 10
   iterations and then held (History)
 - map: voxels of 1 m holding at most 20 points each, fed with every registered sweep (0.5 m voxels), voxels further
   than 80 m from the sensor dropped
Variants: none (no de-skewing), cv (constant-velocity de-skewing), cvi (cv, then the twist is re-estimated from the
registered pose and the sweep de-skewed and registered again, Section 28.3), oracle (de-skewed with the reference,
control only).

Scoring against the reference (base frame; LiDAR poses mapped with T_BASE_LIDAR):
 ATE  root mean square position error after the rigid (SE(3), no scale) alignment of Umeyama (1991)
 drift  relative translation error over path segments of 10, 50, 100 and 200 m started every 10 m, in percent of
        length, and the rotation error per metre (Geiger et al. 2012, the KITTI odometry measure)

Answerability, before the first run. The reference is good to about 1-2 cm (Tao et al. 2025). Chapter 27 measured
the random error of one pairwise registration at about 0.13 deg (triangle 0.21-0.25 deg). A random walk of that size
over the walk's ~6,800 sweeps gives a heading error of about 0.13 x sqrt(6800) = 11 deg, and errors of metres over
the 783 m path; scan-to-map registration averages over many sweeps and should do better. Expected effects are tens of
centimetres per 100 m, far above the reference's error, so ATE and drift are answerable. Variant differences are
judged per 100 m segment with a paired block bootstrap (blocks of 10 consecutive segments, 2,000 draws): with 68
segments the standard error of a mean paired difference is the bootstrap's, reported with every comparison.

Checks, written before the first run:
 O1 (known answer, published) the scoring code gives the ATE of the dataset's own VILENS-SLAM trajectory as 0.16 m
    within 0.01 m (Tao et al. 2025, Table 3: 0.16 m on Keble College 04)
 O2 (known answer, constructed) a synthetic sequence: one real sweep, moved along a known constant-velocity path
    (1.2 m/s, 18 deg/s yaw) with per-point motion applied at its timestamps, 50 sweeps: cv ends within 5 cm and 0.5 deg
    of the known final pose, and none ends more than 20 cm off
 O3 (accounting) every sweep with at least 1,000 returns gets a pose; the TUM file has one line per such sweep
Predictions (not checks): drift of none > cv >= cvi; oracle <= cvi; ATE of cvi below 1 m on the full walk.
History: the first smoke run passed O1 (0.155 m), O2 (4.4 cm, 0.09 deg) and O3, but most sweeps reached the
30-iteration cap (cv 439 of 600, none 374, cvi 474 of 1,200 registrations, oracle 129). Cause tests (diag_iters.py,
rules written before each run): converged-but-jittering refuted (49.7 %); a low cap refuted (with 100 iterations 40 %
still at the cap); switching correspondences supported (frozen after 10 iterations, all 300 sweeps stop on the
threshold). The matches are now held after 10 iterations; the smoke was run again.
History: the full run (6,827 sweeps) passed O3 but its prediction failed badly: ATE none 24.6 m, cv 29.8 m, cvi
14.6 m; KISS-ICP 11.5 m. All stay within 0.5 m of the reference for 240 s and then jump by metres within half a second
(diag_turns.py: fast turns refuted as the main cause; both odometries carry about 2 deg/s of rotation error). The
oracle variant stopped on NaN reference poses inside a sweep (RuntimeWarning in voxel_down): a defect of the control,
open. Cause of the drift: open.
History (19 Dec): diag_offset.py refuted a clock offset (cv's best shift is 0; median 1 s rotation disagreement
0.31 deg over the first 240 s). Against the integrated gyro (independent), the reference's rotation per sweep agrees to
a median 0.06 deg; cv's disagrees by 0.19 deg before 240 s and 0.59 deg after, so the per-sweep error is the odometry's.
The oracle crash: the reference does not cover the point times of the first and last sweeps (2 of 6,827), giving NaN
points. Those sweeps are now de-skewed with the constant-velocity twist and counted (oracle_fallback).
Cause test H_deskew, rule written before the oracle's full run: the oracle differs from cv only in de-skewing. If the
oracle's full-walk ATE is below 1 m and none of its 0.5 s windows is off the reference by more than 1 m or 5 deg,
de-skewing with the constant-velocity twist is supported as the cause of the jumps; if the oracle also jumps (ATE above
5 m), it is refuted and the cause lies in registration or the map; in between, undecided.
Result: the oracle's full run (6,827 sweeps, 2 of them de-skewed with cv as fallback, 117 min) ends at ATE 16.38 m
(drift 14.0 % per 100 m): H_deskew refuted. Chapter 29's lio_cv, which keeps constant-velocity de-skewing but adds the
IMU's prediction and the inertial factors, ends at 0.381 m. The cause of the jumps is therefore not de-skewing; which
of the prediction and the fusion removes them is not separated by a test.
"""
import json, os, sys, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from recon3d import spires as SP
from recon3d.pcd import xyz
from recon3d.runrec import RunRecord

FALLBACK = []                                                            # oracle sweeps de-skewed with cv (History)
KEY = "kb04"; VOX_S = 0.5; VOX_M = 1.0; MAXPTS = 20; MAXD = 1.0; HUBER = 0.1; ITERS = 30; KNN = 8; RMAX_MAP = 80.0; HOLD = 10


def exp6(x):
    T = np.eye(4); T[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix(); T[:3, 3] = x[3:]; return T


def log6(T):
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def voxel_down(p, v):
    k = np.floor(p / v).astype(np.int64); _, i = np.unique(k, axis=0, return_index=True); return p[np.sort(i)]


class Map:
    """Points in voxels of VOX_M with at most MAXPTS each; points further than RMAX_MAP from the sensor dropped."""

    def __init__(self):
        self.pts = np.zeros((0, 3)); self.key = np.zeros(0, np.int64); self.count = {}; self.tree = None

    @staticmethod
    def hash(p):
        k = np.floor(p / VOX_M).astype(np.int64) + (1 << 20)
        return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]

    def add(self, pw, centre):
        keep = np.zeros(len(pw), bool); c = self.count
        for n, k in enumerate(self.hash(pw).tolist()):
            if c.get(k, 0) < MAXPTS:
                c[k] = c.get(k, 0) + 1; keep[n] = True
        self.pts = np.vstack([self.pts, pw[keep]]); self.key = np.r_[self.key, self.hash(pw[keep])]
        near = np.linalg.norm(self.pts - centre, axis=1) <= RMAX_MAP
        if not near.all():
            self.pts, self.key = self.pts[near], self.key[near]
            u, n = np.unique(self.key, return_counts=True); self.count = dict(zip(u.tolist(), n.tolist()))
        self.tree = cKDTree(self.pts)


def deskew(p, tau, t0, xi):
    """Points moved to the sensor frame at t0 under a constant twist xi (per second)."""
    if xi is None:
        return p
    dt = tau - t0; R = Rotation.from_rotvec(np.outer(dt, xi[:3])).as_matrix()
    return np.einsum("nij,nj->ni", R, p) + np.outer(dt, xi[3:])


def register(src, M, X0):
    """Point-to-plane Gauss-Newton of src (sensor frame) onto the map from the guess X0."""
    X = X0.copy(); held = None; it = -1
    for it in range(ITERS):
        q = src @ X[:3, :3].T + X[:3, 3]
        if held is None:
            d, j = M.tree.query(q, k=KNN, distance_upper_bound=MAXD); ok = np.isfinite(d).all(1)
            if ok.sum() < 50:
                break
            nb = M.pts[j[ok]]; mu = nb.mean(1); C = np.einsum("nki,nkj->nij", nb - mu[:, None], nb - mu[:, None])
            w_, V = np.linalg.eigh(C); n = V[:, :, 0]; flat = w_[:, 0] < 0.1 * w_[:, 1]   # keep planar neighbourhoods
            sel = np.nonzero(ok)[0][flat]; n = n[flat]; mu = mu[flat]
            if it + 1 >= HOLD:
                held = (sel, n, mu)
        else:
            sel, n, mu = held
        qo = q[sel]
        r = np.einsum("ni,ni->n", qo - mu, n); A = np.hstack([np.cross(qo, n), n])
        w = np.where(np.abs(r) <= HUBER, 1.0, HUBER / np.abs(r))
        H = A.T @ (A * w[:, None]); g = A.T @ (w * r); dx = -np.linalg.solve(H + 1e-9 * np.eye(6), g)
        X = exp6(dx) @ X
        if np.linalg.norm(dx) < 1e-4:
            break
    return X, it + 1


def sweep_points(a):
    a = a[~SP.dual_duplicate_mask(a)]; p = xyz(a).astype(np.float64); t = a["timestamp"].astype(np.float64)
    r = np.linalg.norm(p, axis=1); k = np.isfinite(r) & (r >= 1) & (r <= 60); return p[k], t[k]


def run(variant, idx, sw, ref=None, log=print):
    """Odometry over sweeps idx. Returns times and LiDAR poses (world = first sweep's frame)."""
    M = Map(); Xs, ts = [], []; xi = None; t_prev = None; ITS = []
    for n, i in enumerate(idx):
        p, tau = sweep_points(sw[i]) if not isinstance(sw, list) else sw[i]
        if len(p) < 1000:
            continue
        t0 = float(np.median(tau))
        G = SP.interp(ref[0], ref[1], tau) @ SP.T_BASE_LIDAR if variant == "oracle" else None
        if variant == "oracle" and np.isfinite(G).all():
            G0 = SP.interp(ref[0], ref[1], [t0])[0] @ SP.T_BASE_LIDAR
            rel = np.linalg.inv(G0) @ G; ps = np.einsum("nij,nj->ni", rel[:, :3, :3], p) + rel[:, :3, 3]
        elif variant == "oracle":                                          # sweep not covered by the reference (History)
            ps = deskew(p, tau, t0, xi); FALLBACK.append(i)
        else:
            ps = deskew(p, tau, t0, xi if variant in ("cv", "cvi") else None)
        src = voxel_down(ps, VOX_S)
        if not Xs:
            X = np.eye(4); its = 0
        else:
            X0 = Xs[-1] @ (exp6(xi * (t0 - t_prev)) if xi is not None else np.eye(4))
            X, its = register(src, M, X0)
            if variant == "cvi":
                xi2 = log6(np.linalg.inv(Xs[-1]) @ X) / (t0 - t_prev)
                src = voxel_down(deskew(p, tau, t0, xi2), VOX_S); X, its2 = register(src, M, X); its += its2
            xi = log6(np.linalg.inv(Xs[-1]) @ X) / (t0 - t_prev)
            if variant == "oracle":
                xi = log6(np.linalg.inv(Xs[-1]) @ X) / (t0 - t_prev)
        if variant in ("cv", "cvi") and Xs:                                # map gets the sweep de-skewed with the final twist
            src = voxel_down(deskew(p, tau, t0, xi), VOX_S)
        M.add(src @ X[:3, :3].T + X[:3, 3], X[:3, 3]); Xs.append(X); ts.append(t0); t_prev = t0; ITS.append(its)
        if n % 500 == 0:
            log(variant, n, len(idx), "iters", its, "map", len(M.pts), flush=True)
    run.iters = ITS
    return np.array(ts), np.array(Xs)


def to_base(Xs):
    return Xs @ np.linalg.inv(SP.T_BASE_LIDAR)


def umeyama(a, b):
    ma, mb = a.mean(0), b.mean(0); U, S, Vt = np.linalg.svd((a - ma).T @ (b - mb) / len(a))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); R = U @ D @ Vt; return R, ma - R @ mb


def score(te, Te, ref):
    """ATE (m) and segment drift of estimated base poses Te at times te against the reference."""
    G = SP.interp(ref[0], ref[1], te); ok = np.isfinite(G[:, 0, 0]); G, Te, te = G[ok], Te[ok], te[ok]
    R, t = umeyama(G[:, :3, 3], Te[:, :3, 3]); e = G[:, :3, 3] - (Te[:, :3, 3] @ R.T + t)
    out = dict(ate_m=float(np.sqrt((e ** 2).sum(1).mean())), poses=int(ok.sum()))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1))]; out["path_m"] = float(s[-1]); seg = {}
    for L in (10, 50, 100, 200):
        rows = []
        for a in np.searchsorted(s, np.arange(0, s[-1] - L, 10.0)):
            b = np.searchsorted(s, s[a] + L)
            if b >= len(s):
                break
            Dg = np.linalg.inv(G[a]) @ G[b]; De = np.linalg.inv(Te[a]) @ Te[b]; E = np.linalg.inv(Dg) @ De
            rows.append((float(s[a]), 100 * np.linalg.norm(E[:3, 3]) / L, np.degrees(np.linalg.norm(Rotation.from_matrix(E[:3, :3]).as_rotvec())) / L))
        seg[str(L)] = dict(n=len(rows), mean_t_pct=float(np.mean([r[1] for r in rows])) if rows else None,
                           mean_r_deg_per_m=float(np.mean([r[2] for r in rows])) if rows else None, rows=rows)
    out["drift"] = seg
    return out


def synthetic(sw, idx):
    """O2: one real sweep as a rigid scene, scanned from a known constant-velocity path with per-point motion."""
    p, tau = sweep_points(sw[idx]); tau = tau - tau.min(); world = p.copy()        # the sweep itself is the world
    v = np.array([0, 0, np.radians(18), 1.2, 0, 0]); seq = []; dt = 0.1
    for k in range(50):
        tk = k * dt + tau                                                            # each point's time in sweep k
        R = Rotation.from_rotvec(np.outer(tk, v[:3])).as_matrix(); t = np.outer(tk, v[3:])   # world <- sensor
        q = np.einsum("nji,nj->ni", R, world - t)                                    # R^T (world - t)
        seq.append((q, k * dt + tau))
    ts, Xs = run("cv", list(range(50)), seq, log=lambda *a, **k: None)
    t_last = ts[-1]; X_true = exp6(v * t_last) ; X_first = exp6(v * ts[0])
    E = np.linalg.inv(np.linalg.inv(X_first) @ X_true) @ Xs[-1]
    errs = [np.linalg.norm((np.linalg.inv(np.linalg.inv(X_first) @ exp6(v * t)) @ X)[:3, 3]) for t, X in zip(ts, Xs)]
    e_t = float(np.linalg.norm(E[:3, 3])); e_r = float(np.degrees(np.linalg.norm(Rotation.from_matrix(E[:3, :3]).as_rotvec())))
    return dict(final_t_m=e_t, final_r_deg=e_r, max_t_m=float(max(errs)), PASS=bool(e_t < 0.05 and e_r < 0.5 and max(errs) < 0.2))


def main(out, smoke, variants):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True)
    ref = SP.tum(SP.seq_dir(KEY) / "processed/trajectory/gt-tum.txt"); sw = SP.Sweeps(KEY)
    ok = np.nonzero(np.isfinite(SP.interp(ref[0], ref[1], sw.t)[:, 0, 0]))[0]
    idx = list(range(ok[0], ok[0] + 600)) if smoke else list(range(ok[0], len(sw)))   # from the first scored sweep on
    cfg = dict(smoke=smoke, variants=variants, VOX_S=VOX_S, VOX_M=VOX_M, MAXPTS=MAXPTS, MAXD=MAXD, HUBER=HUBER, ITERS=ITERS, HOLD=HOLD, KNN=KNN, RMAX_MAP=RMAX_MAP, first=int(idx[0]), n=len(idx))
    with RunRecord(out / "_".join(variants), cfg, [SP.seq_dir(KEY) / "processed/trajectory/gt-tum.txt"]) as rec:
        res = {}
        if "cv" in variants:
            res["O1"] = dict(ate_m=score(*SP.tum(SP.seq_dir(KEY) / "processed/trajectory/vilens-slam-tum.txt"), ref)["ate_m"], published=0.16)
            res["O1"]["PASS"] = bool(abs(res["O1"]["ate_m"] - 0.16) <= 0.01); print("O1", res["O1"], flush=True)
            res["O2"] = synthetic(sw, int(idx[len(idx) // 2])); print("O2", res["O2"], flush=True)
        for v in variants:
            t0 = time.time(); ts, Xs = run(v, idx, sw, ref); Tb = to_base(Xs)
            np.savetxt(out / f"{v}-tum.txt", np.c_[ts, Tb[:, :3, 3], Rotation.from_matrix(Tb[:, :3, :3]).as_quat()], fmt="%.9f")
            sc = score(ts, Tb, ref); expect = sum(1 for i in idx if len(sweep_points(sw[i])[0]) >= 1000) if smoke else None
            res[v] = dict(score=sc, seconds=time.time() - t0, poses=len(ts), O3_expected=expect, O3=None if expect is None else bool(expect == len(ts)),
                          iterations=dict(median=float(np.median(run.iters)), at_cap=int(sum(i >= ITERS for i in run.iters))),
                          oracle_fallback=len(FALLBACK) if v == "oracle" else None)
            print(v, "ATE", round(sc["ate_m"], 3), {L: (round(d["mean_t_pct"], 2) if d["mean_t_pct"] is not None else None) for L, d in sc["drift"].items()}, "s", round(time.time() - t0), flush=True)
        (out / f"odom_{'_'.join(variants)}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    vs = sys.argv[sys.argv.index("--variant") + 1].split(",") if "--variant" in sys.argv else ["none", "cv", "cvi", "oracle"]
    main(a[0], "--smoke" in sys.argv, vs)
