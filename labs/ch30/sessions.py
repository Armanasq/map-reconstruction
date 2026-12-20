"""Chapter 30.4: align two sessions of Keble College (03 onto 04) from loops between them.

    python -W error -m labs.ch30.sessions OUT_DIR [--smoke]

Trajectories: the dataset's VILENS-SLAM estimate of each session (an estimate shipped with Spires, not the reference).
Each starts in its own frame; both frames have z within 0.24 deg of the survey's vertical (measured when this lab was
planned), so submaps are levelled with the trajectory's own roll and pitch.
Steps:
 1. keyframes every 2 m of travel; a submap per keyframe as in loops.py (sweeps k-2..k+2, 0.2 m voxels) placed with
    the trajectory, expressed in a frame at the keyframe with z up and the keyframe's heading
 2. for every keyframe of 03: the 10 keyframes of 04 nearest in ring key, Scan Context distance, the best below 0.3
    becomes a candidate
 3. verification as in loops.py (FPFH + RANSAC, point-to-plane ICP, at least 60 % of points within 0.2 m)
 4. each verified loop gives an estimate of T_43 (frame of 03 into frame of 04): X04_b Z X03_a^-1; the estimates are
    combined by GNC (truncated least squares) over one Pose3 with one prior factor per loop (sigmas 5 cm, 0.5 deg)
Checks, written before the first run:
 S1 (independent, reference) T_43 against the transform composed from each session's own alignment to its reference
    (Umeyama on positions, evaluation only): within 0.3 m and 1 deg. Tolerance from the two alignments' own residuals
    (VILENS ATE 0.141 m and 0.155 m, measured when this lab was planned)
 S2 (independent, reference) the verified loops' relative poses against the references' relative poses of the same
    two keyframes: median at most 5 cm and 0.5 deg (as C2 of loops.py)
 S3 (accounting) at least 10 verified loops
Smoke: the first 120 s of 03 against all of 04.
    python -W error -m labs.ch30.sessions OUT_DIR [--smoke] --traj lio TUM_03 TUM_04   (own trajectories)
History: the first smoke stopped at once: interp's default 0.15 s gap limit left no VILENS pose (2.7 Hz in 03, 1.1 Hz in 04 on average); now 1 s.
Smoke with VILENS: S1 FAIL (0.277 m, 2.47 deg, 1 inlier of 9), S2 FAIL (5.04 cm, 2.18 deg), S3 FAIL (9 loops).
diag_s2.py (H_traj, rule in its docstring): supported; with the reference trajectories instead of VILENS, S2 is
1.99 cm / 0.18 deg over 16 loops. Remedy, criteria unchanged: each session's own LiDAR-inertial trajectory (Chapter
29's lio.py run on 03 and on 04), passed with --traj.
Smoke with them: S2 PASS (3.15 cm, 0.30 deg, 14 loops), S3 PASS, S1 FAIL (1.36 m, 2.27 deg). diag_s1.py (H_local, rule
in its docstring): supported; the loops rebuilt from the references' relative poses give a transform 5.0 cm / 0.08 deg
from the estimate and 1.33 m / 2.22 deg from S1's reference transform: S1 measures the trajectories' local error at
the loop places against their whole-walk alignment, not the loops. S1 stays failed.
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import gtsam
import numpy as np
from scipy.spatial.transform import Rotation

from labs.ch27 import register as RG
from labs.ch28 import odom as O
from labs.ch30 import loops as LP
from recon3d import spires as SP
from recon3d.runrec import RunRecord

A, B = "kb03", "kb04"; KF_D = 2.0; W = int(os.environ.get("WORKERS", "8")); _S = {}


def session(key, tmax=None, source="vilens-slam", path=None):
    path = Path(path) if path else SP.seq_dir(key) / f"processed/trajectory/{source}-tum.txt"
    sw = SP.Sweeps(key); tv, V = SP.tum(path)
    t = sw.t + 0.05                                                                # about the median point time of each sweep
    X = SP.interp(tv, V, t, max_gap=1.0) @ SP.T_BASE_LIDAR; ok = np.nonzero(np.isfinite(X[:, 0, 0]))[0]   # VILENS: 2.7 Hz (03), 1.1 Hz (04)
    if tmax is not None:
        ok = ok[t[ok] < t[ok[0]] + tmax]
    kf = [ok[0]]
    for i in ok[1:]:
        if np.linalg.norm(X[i, :3, 3] - X[kf[-1], :3, 3]) >= KF_D:
            kf.append(i)
    return dict(key=key, t=t, X=X, kf=np.array(kf), path=str(path))


def _init(sessions):
    _S.update(sessions); _S["sw"] = {k: SP.Sweeps(k) for k in sessions}


def submap(args):
    """Submap of keyframe k of session key, in a frame at the keyframe with z up and the keyframe's heading."""
    key, k = args; s = _S[key]; X = s["X"]; out = []
    for i in range(k - 2, k + 3):
        if i < 1 or i >= len(X) or not np.isfinite(X[[i - 1, i], 0, 0]).all():
            continue
        p, tau = O.sweep_points(_S["sw"][key][i]); t0 = float(np.median(tau))
        xi = O.log6(np.linalg.inv(X[i - 1]) @ X[i]) / (s["t"][i] - s["t"][i - 1]); ps = O.deskew(p, tau, t0, xi)
        out.append(ps @ X[i][:3, :3].T + X[i][:3, 3])
    yaw = np.arctan2(X[k][1, 0], X[k][0, 0]); F = np.eye(4); F[:3, :3] = Rotation.from_euler("z", yaw).as_matrix(); F[:3, 3] = X[k][:3, 3]
    Fi = np.linalg.inv(F); P = np.vstack(out) @ Fi[:3, :3].T + Fi[:3, 3]
    L = np.linalg.inv(X[k]) @ F                                                    # levelled frame -> LiDAR frame of the keyframe
    return (key, int(k)), (O.voxel_down(P, 0.2), L)


def verify(args):
    a, b = args; (pa, La), (pb, Lb) = _S["sub"][(A, a)], _S["sub"][(B, b)]
    S, Tt = RG.cloud(pa, 0.2), RG.cloud(pb, 0.2); Tg = RG.fpfh(S, Tt, seed=3004)
    T1 = RG.reg.registration_icp(S, Tt, 1.0, Tg, RG.reg.TransformationEstimationPointToPlane()).transformation
    T2 = RG.reg.registration_icp(S, Tt, 0.3, T1, RG.reg.TransformationEstimationPointToPlane()).transformation
    from scipy.spatial import cKDTree
    fit = float((cKDTree(pb).query(pa @ T2[:3, :3].T + T2[:3, 3])[0] < 0.2).mean())
    return a, b, Lb @ T2 @ np.linalg.inv(La), fit                                  # pose of a's LiDAR frame in b's LiDAR frame


def robust_mean(Ts):
    g = gtsam.NonlinearFactorGraph(); v = gtsam.Values(); nm = gtsam.noiseModel.Diagonal.Sigmas(LP.SIG)
    for T in Ts:
        g.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(T), nm))
    v.insert(0, gtsam.Pose3(Ts[len(Ts) // 2])); p = gtsam.GncLMParams(); p.setLossType(gtsam.GncLossType.TLS)
    opt = gtsam.GncLMOptimizer(g, v, p); r = opt.optimize(); return r.atPose3(0).matrix(), np.asarray(opt.getWeights())


def reference_transform(s):
    tg, G = SP.tum(SP.seq_dir(s["key"]) / "processed/trajectory/gt-tum.txt"); tv, V = SP.tum(s["path"])
    Gi = SP.interp(tg, G, tv); ok = np.isfinite(Gi[:, 0, 0]); R, t = O.umeyama(Gi[ok, :3, 3], V[ok, :3, 3])
    S = np.eye(4); S[:3, :3] = R; S[:3, 3] = t; return S                           # survey <- trajectory frame


def main(out, smoke, source="vilens-slam", traj=None):
    out = Path(out) / ("smoke" if smoke else "full") / source; out.mkdir(parents=True, exist_ok=True)
    traj = traj or (None, None)
    sa, sb = session(A, 120.0 if smoke else None, source, traj[0]), session(B, source=source, path=traj[1])
    cfg = dict(smoke=smoke, source=source, traj=[Path(x).name if x else None for x in traj], KF_D=KF_D, SC=[LP.NR, LP.NS, LP.RMAXSC, LP.SC_TH], INL=LP.INL)
    paths = [Path(sa["path"]), Path(sb["path"])] + [SP.seq_dir(k) / "processed/trajectory/gt-tum.txt" for k in (A, B)]
    with RunRecord(out, cfg, paths):
        t0 = time.time(); res = dict(keyframes={A: len(sa["kf"]), B: len(sb["kf"])})
        jobs = [(A, int(k)) for k in sa["kf"]] + [(B, int(k)) for k in sb["kf"]]
        with ProcessPoolExecutor(W, initializer=_init, initargs=({A: sa, B: sb},)) as pool:
            sub = dict(pool.map(submap, jobs, chunksize=8))
        sc = {k: LP.scan_context(v[0]) for k, v in sub.items()}; rk = {k: np.array([np.count_nonzero(r) / LP.NS for r in v]) for k, v in sc.items()}
        kb_ = [(B, int(k)) for k in sb["kf"]]; cand = []
        for k in sa["kf"]:
            near = sorted(kb_, key=lambda j: np.linalg.norm(rk[(A, int(k))] - rk[j]))[:10]
            (d, _), j = min(((LP.sc_distance(sc[(A, int(k))], sc[j]), j) for j in near), key=lambda x: x[0][0])
            if d < LP.SC_TH:
                cand.append((int(k), j[1]))
        res["candidates"] = len(cand); print("keyframes", res["keyframes"], "candidates", len(cand), round(time.time() - t0), "s", flush=True)
        _S.update({A: sa, B: sb, "sub": sub})                                     # inherited by the forked workers (no pickling)
        with ProcessPoolExecutor(W, mp_context=__import__("multiprocessing").get_context("fork")) as pool:
            ver = list(pool.map(verify, cand, chunksize=2))
        acc = [(a, b, Z) for a, b, Z, f in ver if f >= LP.INL]; res["S3"] = dict(verified=len(acc), PASS=bool(len(acc) >= 10))
        ref = {k: SP.tum(SP.seq_dir(k) / "processed/trajectory/gt-tum.txt") for k in (A, B)}; e = []
        for a, b, Z in acc:
            Ga = SP.interp(*ref[A], [sa["t"][a]])[0] @ SP.T_BASE_LIDAR; Gb = SP.interp(*ref[B], [sb["t"][b]])[0] @ SP.T_BASE_LIDAR
            if np.isfinite(Ga[0, 0]) and np.isfinite(Gb[0, 0]):
                e.append(RG.err(np.linalg.inv(Gb) @ Ga, Z))
        e = np.array(e).reshape(-1, 2)
        res["S2"] = dict(n=len(e), median_m=float(np.median(e[:, 0])) if len(e) else None, median_deg=float(np.median(e[:, 1])) if len(e) else None)
        res["S2"]["PASS"] = bool(len(e) and res["S2"]["median_m"] <= 0.05 and res["S2"]["median_deg"] <= 0.5)
        if acc:
            Ts = [sb["X"][b] @ Z @ np.linalg.inv(sa["X"][a]) for a, b, Z in acc]; T, w = robust_mean(Ts)
            Tref = np.linalg.inv(reference_transform(sb)) @ reference_transform(sa); dt, dr = RG.err(Tref, T)
            res["S1"] = dict(error_m=dt, error_deg=dr, inliers=int((w >= 0.5).sum()), T=T.tolist(), T_reference=Tref.tolist(), PASS=bool(dt <= 0.3 and dr <= 1.0))
            np.savez_compressed(out / "sessions.npz", T=T, Tref=Tref, loops=np.array([(a, b) for a, b, _ in acc]), Ts=np.array(Ts), w=w,
                                ka=sa["kf"], kb=sb["kf"], Xa=sa["X"][sa["kf"]], Xb=sb["X"][sb["kf"]])
        else:
            res["S1"] = dict(PASS=False, note="no verified loop")
        res["seconds"] = time.time() - t0; print(json.dumps({k: res[k] for k in ("S1", "S2", "S3")}, default=str)[:1500], flush=True)
        (out / "sessions.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]; tr = None; src = "vilens-slam"
    if "--traj" in a:                                                              # --traj NAME TUM_03 TUM_04
        i = a.index("--traj"); src, tr = a[i + 1], (a[i + 2], a[i + 3]); a = a[:i] + a[i + 4:]
    main(a[0], "--smoke" in a, src, tr)
