"""Chapter 27: pairwise registration of real sweeps, and the basin of convergence of each method.

    python -W error -m labs.ch27.register OUT_DIR [--smoke]

Data. Keble College 04, raw sweeps, dual-return duplicates removed, ranges 1-60 m. Each sweep is de-skewed with the
reference trajectory and expressed in the LiDAR frame at its median time, so that the lab measures registration alone;
Chapter 28 removes the reference from de-skewing. The reference relative pose of a pair is T_ts = G_t^-1 G_s, where
G is the reference pose of the LiDAR at the sweep's median time.

Pairs. 60 source sweeps spread evenly over the walk (smoke: 4); each is paired with the sweep k later, k in
1, 2, 5, 10, 20 (0.1-2 s, a median 0.12-2.4 m of travel; smoke: 1 and 10).

Methods (Open3D 0.20 unless stated), all on 0.2 m voxel-downsampled clouds, at most 60 iterations, correspondences
within 1.0 m:
 p2p   point-to-point ICP (Besl and McKay 1992)
 p2l   point-to-plane ICP (Chen and Medioni 1992); target normals from 20 neighbours within 1 m
 gicp  generalised ICP (Segal et al. 2009); covariances from 20 neighbours
 ndt   point-to-distribution NDT (Biber and Strasser 2003; Magnusson 2009), written here (ndt()): 1 m cells of the
       target with at least 6 points, damped Gauss-Newton on the score
 fpfh  global: FPFH features (Rusu et al. 2009) on 0.5 m voxels, radius 2.5 m, mutual nearest matches, RANSAC
       (Fischler and Bolles 1981) with an edge-length check, 100,000 samples, seed 2701 (fpfh()), then p2l refinement
Initial guesses. The reference relative pose composed with a perturbation: a translation of 0, 0.25, 0.5, 1, 2 or 4 m
in a random direction, or a rotation of 0, 5, 10, 20, 45 or 90 deg about a random axis through the sensor; 8 draws per
level and pair (smoke: 2), seed 2700. fpfh ignores the guess, so it runs once per pair.
Success of a trial: its result is within 5 cm and 0.5 deg of the same method's result from the unperturbed guess.
Measured against the method's own optimum, not the reference, so the 1-2 cm error of the reference does not count
as a failure; accuracy against the reference is reported separately (A1). The basin radius of a method at a
separation is the largest level whose success rate is at least 0.9.

Answerability, computed before the first run. Per method, separation and level there are 60 x 8 = 480 trials, so
a success rate has a standard error of at most 0.023 and a basin radius is decided at the 0.9 threshold to about
+-0.05 in rate. Methods are compared on the same trials (McNemar): with 480 pairs and discordance near 20 %, a
difference of 0.06 in success rate is detectable at 5 % with 80 % power. The smoke run (4 pairs x 2 draws = 8 trials
per cell) answers nothing about rates; it tests the code end to end.

Checks, written before the first run:
 K1 (known answer, constructed) a sweep and a copy moved by a known transform (0.3 m, 3 deg about a fixed axis) with
    independent 1 cm Gaussian noise: from the identity guess p2p, p2l, gicp and ndt recover the transform within
    1 cm and 0.1 deg; fpfh within 10 cm and 1 deg
 K2 (known answer, independent source: the reference trajectory, stated accurate to about 1-2 cm) at k = 1, the p2l
    result from the reference guess differs from the reference by a median below 3 cm and 0.3 deg
 K3 (accounting) trials = pairs x separations x (6 + 6 levels) x draws for each local method, one per pair for fpfh;
    every trial has a finite result
Predictions (not checks): P1 p2l and gicp have larger translation basins than p2p at every separation; P2 every
basin shrinks with separation; P3 the success of fpfh does not depend on the guess but its result without refinement
is further from the reference than p2l's; P4 trials fail more often in pairs whose point-to-plane information has a
small least eigenvalue (degeneracy, Zhang et al. 2016).
History: the smoke run passed K1 (all local methods within 0.6 mm and 0.005 deg, fpfh 19 mm and 0.02 deg) and K3
(768 trials) and FAILED K2 (median 0.020 m and 0.508 deg over 4 pairs, criterion 0.3 deg). Cause tests diag_k2.py,
diag_k2b.py and diag_k2c.py: a pull towards zero motion refuted; per-pose reference error as the main part refuted;
non-convergence, the correspondence distance, the voxel size and the de-skewing all refuted as causes of p2l's own
triangle inconsistency, which stays at 0.19-0.30 deg and equals the disagreement with the reference over 40 pairs
(0.27-0.29 deg). Correction (19 Dec): the triangle does not equal the disagreement; with independent errors it puts
one registration's error near 0.12 deg (0.08 deg per axis), so about 0.17 deg per axis of the 0.285 deg belongs to the
reference's relative pose, which does not grow with separation. Second correction (22 and 23 Dec): the triangle hides errors
that belong to one sweep. With the 20 nearest neighbours for the normals p2l lies 0.117 deg from the reference, so most of
the 0.285 deg came from the normals within 1 m (diag_whose.py, diag_basin.py). The 4-pair smoke median was a high draw.
K2 stays failed for the smoke run; the full run is decided by the same criterion.
History: the first full run passed K1, K2 (0.285 deg over 60 pairs) and K3 (115,200 trials). Its fpfh K1 error
(7.6 mm) differed from the smoke run's (18.8 mm): Open3D 0.20's RANSAC gave different answers for the same input and
the same seed (o3d.utility.random.seed), with one thread or many, so a rerun could not reproduce it. RANSAC is now
written here with a fixed generator; FPFH features still come from Open3D. Smoke and full were run again.
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from recon3d import spires as SP
from recon3d.runrec import RunRecord

KEY = "kb04"; VOX = 0.2; VOX_G = 0.5; MAXD = 1.0; ITERS = 60; NDT_CELL = 1.0
SEPS = (1, 2, 5, 10, 20); TLEV = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0); RLEV = (0.0, 5.0, 10.0, 20.0, 45.0, 90.0)
LOCAL = ("p2p", "p2l", "gicp", "ndt"); TOL_T, TOL_R = 0.05, 0.5
reg = o3d.pipelines.registration
_G = {}


def _init():
    ts, T = SP.tum(SP.seq_dir(KEY) / "processed/trajectory/gt-tum.txt")
    _G.update(sw=SP.Sweeps(KEY), ts=ts, T=T)


def sweep(i):
    """Sensor-frame points of sweep i (de-skewed with the reference) and the LiDAR pose G at its median time."""
    a = _G["sw"][i]; a = a[~SP.dual_duplicate_mask(a)]
    d = SP.deskew(a, _G["ts"], _G["T"])
    G = SP.interp(_G["ts"], _G["T"], [np.median(d["t"])])[0] @ SP.T_BASE_LIDAR
    if not np.isfinite(G).all():
        return None, None
    Gi = np.linalg.inv(G)
    return d["p"] @ Gi[:3, :3].T + Gi[:3, 3], G


def cloud(p, vox):
    c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p)).voxel_down_sample(vox)
    c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=20))
    return c


def err(A, B):
    """Translation (m) and rotation (deg) of A^-1 B."""
    D = np.linalg.inv(A) @ B
    return float(np.linalg.norm(D[:3, 3])), float(np.degrees(np.linalg.norm(Rotation.from_matrix(D[:3, :3]).as_rotvec())))


class NDT:
    """Point-to-distribution NDT. Target: Gaussian per 1 m cell (>= 6 points), covariance eigenvalues floored at 1e-3 of
    the largest (Magnusson 2009, Section 6.2). Score of a transformed source point q in its cell: -d1 exp(-d2/2 e'S e),
    e = q - mu, S = C^-1, minimised as d1 exp(-d2/2 e'S e) (d1 < 0), with d1, d2 from a 0.55 outlier ratio (Magnusson 2009, eq. 6.8). Optimised over a left
    perturbation (rotation vector, translation) by damped Gauss-Newton with the positive part of the Hessian."""

    def __init__(self, tgt, cell=NDT_CELL):
        k = np.floor(tgt / cell).astype(np.int64); o = np.lexsort(k.T[::-1]); k, p = k[o], tgt[o]
        cut = np.nonzero(np.any(np.diff(k, axis=0), axis=1))[0] + 1; st = np.r_[0, cut]; en = np.r_[cut, len(k)]
        self.cell = cell; self.idx = {}; mu, S = [], []
        for a, b in zip(st, en):
            if b - a < 6:
                continue
            x = p[a:b]; m = x.mean(0); C = np.cov(x.T); w, V = np.linalg.eigh(C); w = np.maximum(w, 1e-3 * w[-1])
            self.idx[tuple(k[a])] = len(mu); mu.append(m); S.append(V @ np.diag(1 / w) @ V.T)
        self.mu = np.array(mu); self.S = np.array(S)
        c1, c2 = 10 * (1 - 0.55), 0.55 / cell ** 3                       # Magnusson 2009, eq. 6.8
        d3 = -np.log(c2); self.d1 = -np.log(c1 + c2) - d3; self.d2 = -2 * np.log((-np.log(c1 * np.exp(-0.5) + c2) - d3) / self.d1)

    def score(self, q, grad=False):
        kk = np.floor(q / self.cell).astype(np.int64); j = np.array([self.idx.get(tuple(x), -1) for x in kk]); m = j >= 0
        e = q[m] - self.mu[j[m]]; S = self.S[j[m]]; Se = np.einsum("nij,nj->ni", S, e)
        w = np.exp(-0.5 * self.d2 * np.einsum("ni,ni->n", e, Se)); s = self.d1 * float(w.sum())   # d1 < 0: minimise
        if not grad:
            return s
        qm = q[m]; J = np.zeros((len(qm), 3, 6)); J[:, :, 3:] = np.eye(3)
        J[:, 0, 1], J[:, 0, 2] = qm[:, 2], -qm[:, 1]; J[:, 1, 0], J[:, 1, 2] = -qm[:, 2], qm[:, 0]; J[:, 2, 0], J[:, 2, 1] = qm[:, 1], -qm[:, 0]
        c = -self.d1 * self.d2 * w                                          # d score / d e = c (S e), c > 0
        g = np.einsum("n,ni,nij->j", c, Se, J); H = np.einsum("n,nki,nkl,nlj->ij", c, J, S, J)
        return s, g, H

    def align(self, src, T0, iters=ITERS):
        T = T0.copy(); lam = 1e-3
        q = src @ T[:3, :3].T + T[:3, 3]; s, g, H = self.score(q, True)
        for _ in range(iters):
            dx = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)
            D = np.eye(4); D[:3, :3] = Rotation.from_rotvec(dx[:3]).as_matrix(); D[:3, 3] = dx[3:]
            Tn = D @ T; qn = src @ Tn[:3, :3].T + Tn[:3, 3]; sn = self.score(qn)
            if sn < s:
                T, s = Tn, sn; s, g, H = self.score(qn, True); lam = max(lam / 3, 1e-6)
                if np.linalg.norm(dx) < 1e-6:
                    break
            else:
                lam *= 10
                if lam > 1e6:
                    break
        return T


def local(name, S, Tt, T0, ndt=None):
    if name == "ndt":
        return ndt.align(np.asarray(S.points), T0)
    crit = reg.ICPConvergenceCriteria(max_iteration=ITERS)
    if name == "gicp":
        return reg.registration_generalized_icp(S, Tt, MAXD, T0, reg.TransformationEstimationForGeneralizedICP(), crit).transformation
    est = reg.TransformationEstimationPointToPoint() if name == "p2p" else reg.TransformationEstimationPointToPlane()
    return reg.registration_icp(S, Tt, MAXD, T0, est, crit).transformation


def kabsch(P, Q):
    """R, t minimising sum |R P_i + t - Q_i|^2 (Arun et al. 1987), batched over a leading axis."""
    p, q = P.mean(-2, keepdims=True), Q.mean(-2, keepdims=True)
    U, _, Vt = np.linalg.svd(np.swapaxes(P - p, -1, -2) @ (Q - q))
    d = np.sign(np.linalg.det(np.swapaxes(Vt, -1, -2) @ np.swapaxes(U, -1, -2)))
    D = np.zeros(U.shape); D[..., 0, 0] = 1; D[..., 1, 1] = 1; D[..., 2, 2] = d
    R = np.swapaxes(Vt, -1, -2) @ D @ np.swapaxes(U, -1, -2)
    return R, q[..., 0, :] - np.einsum("...ij,...j->...i", R, p[..., 0, :])


def fpfh(S, Tt, seed=2701, iters=100000, batch=5000):
    """FPFH (Open3D) on 0.5 m voxels, mutual nearest neighbours in feature space, then RANSAC written here with a fixed
    generator (Open3D 0.20's RANSAC is not reproducible even with its seed set, History): 3 matches per sample, an
    edge-length check (ratio >= 0.9, as Open3D's CorrespondenceCheckerBasedOnEdgeLength), inliers within 0.75 m;
    the best hypothesis is refitted on its inliers."""
    def feat(c):
        d = c.voxel_down_sample(VOX_G); d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=30))
        f = reg.compute_fpfh_feature(d, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * VOX_G, max_nn=100))
        return np.asarray(d.points), np.asarray(f.data).T
    (ps, fs), (pt, ft) = feat(S), feat(Tt); th = 1.5 * VOX_G
    a = cKDTree(ft).query(fs, workers=-1)[1]; b = cKDTree(fs).query(ft, workers=-1)[1]; i = np.nonzero(b[a] == np.arange(len(a)))[0]
    P, Q = ps[i], pt[a[i]]; rng = np.random.default_rng(seed); best, bestn = None, -1
    if len(P) < 3:
        return np.eye(4)
    for _ in range(iters // batch):
        k = rng.integers(0, len(P), (batch, 3)); A, B = P[k], Q[k]
        ea = np.linalg.norm(A - A[:, [1, 2, 0]], axis=2); eb = np.linalg.norm(B - B[:, [1, 2, 0]], axis=2)
        ok = np.all(np.minimum(ea, eb) >= 0.9 * np.maximum(ea, eb), axis=1) & (ea.min(1) > 1e-6)
        if not ok.any():
            continue
        R, t = kabsch(A[ok], B[ok]); r = np.einsum("bij,nj->bni", R, P) + t[:, None] - Q[None]
        n = (np.einsum("bni,bni->bn", r, r) < th * th).sum(1); j = int(np.argmax(n))
        if n[j] > bestn:
            bestn, best = int(n[j]), (R[j], t[j])
    R, t = best; inl = np.linalg.norm(P @ R.T + t - Q, axis=1) < th
    R, t = kabsch(P[inl][None], Q[inl][None]); T = np.eye(4); T[:3, :3] = R[0]; T[:3, 3] = t[0]
    return T


def information(S, Tt, T):
    """Point-to-plane information (6 x 6, rotation then translation) at T, per correspondence."""
    p = np.asarray(S.points) @ T[:3, :3].T + T[:3, 3]; tp = np.asarray(Tt.points); tn = np.asarray(Tt.normals)
    dist, j = cKDTree(tp).query(p, distance_upper_bound=MAXD); m = np.isfinite(dist)
    n = tn[j[m]]; A = np.hstack([np.cross(p[m], n), n])
    return A.T @ A / max(m.sum(), 1)


def perturb(rng, kind, lev):
    D = np.eye(4); v = rng.normal(size=3); v /= np.linalg.norm(v)
    if kind == "t":
        D[:3, 3] = lev * v
    else:
        D[:3, :3] = Rotation.from_rotvec(np.radians(lev) * v).as_matrix()
    return D


def job(args):
    i, k, ndraw, seed = args
    ps, Gs = sweep(i); pt, Gt = sweep(i + k)
    if ps is None or pt is None:
        return None
    S, Tt = cloud(ps, VOX), cloud(pt, VOX); Tref = np.linalg.inv(Gt) @ Gs; ndt = NDT(np.asarray(Tt.points))
    rng = np.random.default_rng(seed); out = dict(i=i, k=k, travel_m=float(np.linalg.norm(Tref[:3, 3])), base={}, trials=[])
    for m in LOCAL:
        T = local(m, S, Tt, Tref, ndt); out["base"][m] = dict(T=T.tolist(), vs_ref=err(Tref, T))
    I = information(S, Tt, np.array(out["base"]["p2l"]["T"])); w = np.linalg.eigvalsh(I[3:, 3:])
    out["min_eig_translation"] = float(w[0]); out["eig_all"] = np.linalg.eigvalsh(I).tolist()
    t0 = time.time(); Tg = fpfh(S, Tt); Tgr = local("p2l", S, Tt, Tg)
    out["fpfh"] = dict(raw_vs_ref=err(Tref, Tg), refined_vs_ref=err(Tref, Tgr), refined_vs_base=err(np.array(out["base"]["p2l"]["T"]), Tgr), seconds=time.time() - t0)
    for kind, levs in (("t", TLEV), ("r", RLEV)):
        for lev in levs:
            for d in range(ndraw):
                D = perturb(rng, kind, lev); T0 = Tref @ D
                for m in LOCAL:
                    T = local(m, S, Tt, T0, ndt); e = err(np.array(out["base"][m]["T"]), T)
                    out["trials"].append((m, kind, lev, d, e[0], e[1], bool(e[0] < TOL_T and e[1] < TOL_R)))
    return out


def k1():
    """Known-answer test on one real sweep and a moved, noisy copy of it."""
    _init(); n = len(_G["sw"]); p, _ = sweep(n // 2); rng = np.random.default_rng(27)
    Tk = np.eye(4); Tk[:3, :3] = Rotation.from_rotvec(np.radians(3) * np.array([0.3, 0.2, 0.93]) / np.linalg.norm([0.3, 0.2, 0.93])).as_matrix(); Tk[:3, 3] = [0.24, -0.15, 0.1]
    tgt = p + rng.normal(0, 0.01, p.shape); src = (p - Tk[:3, 3]) @ Tk[:3, :3] + rng.normal(0, 0.01, p.shape)   # src = Tk^-1 p
    S, Tt = cloud(src, VOX), cloud(tgt, VOX); ndt = NDT(np.asarray(Tt.points)); res = {}
    for m in LOCAL:
        res[m] = err(Tk, local(m, S, Tt, np.eye(4), ndt))
    res["fpfh"] = err(Tk, fpfh(S, Tt))
    ok = all(res[m][0] < 0.01 and res[m][1] < 0.1 for m in LOCAL) and res["fpfh"][0] < 0.1 and res["fpfh"][1] < 1
    return dict(errors_m_deg=res, translation_m=float(np.linalg.norm(Tk[:3, 3])), PASS=bool(ok))


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); _init(); n = len(_G["sw"])
    npair, ndraw, seps = (4, 2, (1, 10)) if smoke else (60, 8, SEPS)
    ok = [i for i in range(n - max(seps)) if np.isfinite(SP.interp(_G["ts"], _G["T"], [_G["sw"].t[i], _G["sw"].t[i + max(seps)]])).all()]
    src = [ok[int(j)] for j in np.linspace(0, len(ok) - 1, npair + 2)[1:-1]]
    W = int(os.environ.get("WORKERS", "16")); cfg = dict(smoke=smoke, VOX=VOX, VOX_G=VOX_G, MAXD=MAXD, ITERS=ITERS, NDT_CELL=NDT_CELL, seps=seps, TLEV=TLEV, RLEV=RLEV,
                                                          ndraw=ndraw, sources=src, TOL_T=TOL_T, TOL_R=TOL_R)
    with RunRecord(out, cfg, [SP.seq_dir(KEY) / "processed/trajectory/gt-tum.txt"]) as rec:
        res = dict(K1=k1()); print("K1", res["K1"], flush=True)
        jobs = [(i, k, ndraw, 2700 + 1000 * k + i) for i in src for k in seps]
        with ProcessPoolExecutor(W, initializer=_init) as pool:
            pairs = [r for r in pool.map(job, jobs) if r is not None]
        res["pairs_used"] = len(pairs); res["pairs_planned"] = len(jobs)
        e1 = np.array([p["base"]["p2l"]["vs_ref"] for p in pairs if p["k"] == 1])
        res["K2"] = dict(n=len(e1), median_t_m=float(np.median(e1[:, 0])), median_r_deg=float(np.median(e1[:, 1])))
        res["K2"]["PASS"] = bool(res["K2"]["median_t_m"] < 0.03 and res["K2"]["median_r_deg"] < 0.3)
        tr = [t for p in pairs for t in p["trials"]]; expect = len(pairs) * (len(TLEV) + len(RLEV)) * ndraw * len(LOCAL)
        res["K3"] = dict(trials=len(tr), expected=expect, finite=bool(all(np.isfinite(t[4]) and np.isfinite(t[5]) for t in tr)))
        res["K3"]["PASS"] = bool(len(tr) == expect and res["K3"]["finite"])
        tab = {}
        for m in LOCAL:
            for k in seps:
                for kind, levs in (("t", TLEV), ("r", RLEV)):
                    rates = []
                    for lev in levs:
                        s = [t[6] for p in pairs if p["k"] == k for t in p["trials"] if t[0] == m and t[1] == kind and t[2] == lev]
                        rates.append((lev, float(np.mean(s)), len(s)))
                    good = [lev for lev, r_, _ in rates if r_ >= 0.9]; rad = 0.0
                    for lev, r_, _ in rates:
                        if r_ < 0.9:
                            break
                        rad = lev
                    tab[f"{m}|{k}|{kind}"] = dict(rates=rates, basin=rad)
        res["basins"] = tab
        res["accuracy_vs_reference"] = {m: {str(k): dict(median_t_m=float(np.median([p["base"][m]["vs_ref"][0] for p in pairs if p["k"] == k])),
                                                          median_r_deg=float(np.median([p["base"][m]["vs_ref"][1] for p in pairs if p["k"] == k]))) for k in seps} for m in LOCAL}
        res["fpfh"] = {str(k): dict(success_vs_base=float(np.mean([p["fpfh"]["refined_vs_base"][0] < TOL_T and p["fpfh"]["refined_vs_base"][1] < TOL_R for p in pairs if p["k"] == k])),
                                    raw_median_t_m=float(np.median([p["fpfh"]["raw_vs_ref"][0] for p in pairs if p["k"] == k])),
                                    raw_median_r_deg=float(np.median([p["fpfh"]["raw_vs_ref"][1] for p in pairs if p["k"] == k])),
                                    seconds_median=float(np.median([p["fpfh"]["seconds"] for p in pairs if p["k"] == k]))) for k in seps}
        res["PASS"] = bool(res["K1"]["PASS"] and res["K2"]["PASS"] and res["K3"]["PASS"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "pairs.json").write_text(json.dumps(pairs)); (out / "register.json").write_text(json.dumps(res, indent=1))
        rec.extra.update(PASS=res["PASS"])
    print(json.dumps({k: v for k, v in res.items() if k in ("K1", "K2", "K3", "PASS", "pairs_used")}, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
