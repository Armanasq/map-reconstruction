"""Chapter 30: loop closure and pose-graph optimisation on Keble College 04.

    python -W error -m labs.ch30.loops OUT_DIR TRAJ_TUM [--smoke] [--name NAME]

Input: an odometry trajectory (base frame, TUM) from Chapter 28 or 29, and the raw sweeps and IMU. Nothing from the
reference trajectory or the survey enters the estimate; both are read afterwards to score, and the reference by C2.

Steps:
 1. keyframes: the first sweep, then every sweep after 1 m of travel or 15 deg of rotation since the last keyframe
 2. a submap per keyframe: sweeps k-2..k+2 de-skewed with the trajectory's own twist and placed with its poses,
    0.2 m voxels, in a levelled frame: the keyframe's LiDAR frame rotated so that z is along the mean specific force of
    the IMU over +-0.5 s (no trajectory enters the levelling)
 3. place recognition: Scan Context (Kim and Kim 2018) of each submap, 20 rings x 60 sectors to 40 m, the highest
    point per bin; for each keyframe the 10 earlier keyframes (at least 60 s earlier) nearest in ring key, then the
    column-shift distance; the best becomes a candidate if its distance is below 0.3
 4. verification: FPFH + RANSAC (Chapter 27's seeded implementation) between the two submaps, refined with
    point-to-plane ICP (1 m, then 0.3 m correspondences); accepted if at least 60 % of the source points lie within
    0.2 m of the target after the refinement
 5. pose graph (gtsam): one Pose3 per keyframe, odometry factors between consecutive keyframes (sigmas 5 cm and 0.5
    deg), loop factors with the verified relative pose (sigmas 5 cm and 0.5 deg); solved with graduated non-convexity
    (GncLMOptimizer, truncated least squares; Yang et al. 2020) and, for comparison, plain Levenberg-Marquardt
 6. every sweep's pose: its keyframe's correction applied to the odometry pose (the last keyframe at or before it)

Checks, written before the first run:
 C1 (known answer, constructed) a square walked four times, 400 poses, 1 m steps: exact odometry and loop factors,
    the solver started from poses with 1 deg of yaw drift per side (4.7 m off at worst); the truth is the
    optimum, so the optimised poses must be within 1 cm of it
 C2 (independent, reference) the accepted loops' relative poses against the reference's relative pose of the same
    two keyframes: median error at most 5 cm and 0.5 deg, and at least 95 % of accepted loops within 0.5 m and 5 deg
 C3 (robustness, constructed) 20 false loops (random keyframe pairs more than 20 m apart in the odometry, relative
    pose identity) added to the verified ones: with GNC the ATE stays within 10 % of the GNC result without them
 C4 (accounting) every sweep of the input trajectory gets a corrected pose
Scores, before and after: ATE and drift (Chapter 28's score), and the map against the survey: every 5th sweep,
de-skewed with the trajectory's own twist, 0.1 m voxels, placed after one rigid alignment of the trajectory's positions
to the reference (Umeyama, evaluation only); precision at 5 and 10 cm against the whole survey, recall against the
survey within 15 m of the reference path (Chapter 15's protocol).
Predictions (not checks): ATE after loop closure below half of the input's; precision at 10 cm rises; plain LM with
the 20 false loops is worse than GNC with them.
History:
 Smoke 1 (input Chapter 28's cv, first 300 s; GNC with every factor free): C1 PASS (8e-12 m), C4 PASS; C2 FAIL (median
 14.1 cm, 0.44 deg, 97.5 % within 0.5 m / 5 deg; 40 accepted of 131 candidates); C3 FAIL (ATE 0.62 m without the
 false loops, 28.6 m with them).
 C3 cause (diag_c3): GNC switched off 16 of 372 odometry factors and kept 12 of 20 false loops (G_odo, G_false both
 supported). Without false loops it had switched off 2 odometry factors (at 267 s and 279 s, reference errors 1.37
 and 1.19 m against a median of 0.15 m; R_edge refuted by its rule, since the 99th percentile is 1.92 m). With the
 prior and odometry declared known inliers, the false loops change nothing (0.8763 m both; C3's rule PASS), but the
 ATE without them is 0.876 m against the odometry's 0.880 m. Fix: prior and odometry are known inliers.
 C2 cause (diag_c2): the same loops registered with submaps placed by the reference's relative poses give 2.6 cm
 (0.14 deg), with single sweeps 7.0 cm, with the odometry 14.1 cm: H_blur undecided by its rule. Next test, rule
 written before it: with submaps built from Chapter 29's LiDAR-inertial trajectory (no reference), C2's median is at
 most 5 cm (H_blur2).
 Result (smoke, input Chapter 29's lio trajectory, first 300 s): C1 PASS, C2 PASS (median 1.67 cm, 0.16 deg, 60
 accepted loops, all within 0.5 m / 5 deg), C3 PASS (0.0730 m with and without the false loops), C4 PASS: H_blur2
 supported. C2 stays failed for the cv input; its cause is the blur of the submaps by that odometry.
 Full cv run: its map scoring ran for 10 h without finishing (stopped); the map lies up to 58 m from the survey.
 Distances are now capped at 1 m in map_scores (the scores use 5 and 10 cm only); check: the lio smoke run re-run
 with the cap must reproduce its recorded map scores exactly: identical (all ten values), no warnings.
Answerability: the walk revisits places from 180 s to 690 s (3,958 pairs of every 5th sweep within 3 m of each other
and more than 60 s apart, by the reference); expected ATE changes are of the order of the input's (metres), far above
the reference's 1-2 cm.
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import gtsam
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from labs.ch27 import register as RG
from labs.ch28 import odom as O
from labs.ch29 import lio as L
from recon3d import spires as SP
from recon3d.metrics import scores
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord

KEY = "kb04"; KF_D, KF_R = 1.0, 15.0; NR, NS, RMAXSC = 20, 60, 40.0; SC_TH = 0.3; GAP = 60.0; INL = 0.6
SIG = np.r_[np.radians([0.5] * 3), [0.05] * 3]
W = int(os.environ.get("WORKERS", "8")); _G = {}


def keyframes(ts, Xs):
    k = [0]
    for i in range(1, len(ts)):
        D = np.linalg.inv(Xs[k[-1]]) @ Xs[i]
        if np.linalg.norm(D[:3, 3]) >= KF_D or np.degrees(Rotation.from_matrix(D[:3, :3]).magnitude()) >= KF_R:
            k.append(i)
    return np.array(k)


def level(t0):
    """Rotation taking the LiDAR frame to a levelled frame (z along the mean specific force over +-0.5 s)."""
    t, a, _ = _G["imu"]; k = (t >= t0 - 0.5) & (t <= t0 + 0.5)
    f = L.T_LIDAR_IMU[:3, :3] @ a[k].mean(0); return Rotation.align_vectors([[0, 0, 1.0]], [f / np.linalg.norm(f)])[0].as_matrix()


def submap(k):
    """Points of sweeps k-2..k+2 (input indices) in keyframe k's levelled frame, 0.2 m voxels."""
    ts, Xs, sid = _G["ts"], _G["Xs"], _G["sid"]; out = []
    for i in range(max(k - 2, 1), min(k + 3, len(ts))):
        p, tau = O.sweep_points(_G["sw"][sid[i]]); t0 = float(np.median(tau))
        xi = O.log6(np.linalg.inv(Xs[i - 1]) @ Xs[i]) / (ts[i] - ts[i - 1]); ps = O.deskew(p, tau, t0, xi)
        D = np.linalg.inv(Xs[k]) @ Xs[i]; out.append(ps @ D[:3, :3].T + D[:3, 3])
    R = level(ts[k]); return O.voxel_down(np.vstack(out) @ R.T, 0.2), R


def scan_context(p):
    r = np.linalg.norm(p[:, :2], axis=1); a = np.arctan2(p[:, 1], p[:, 0]) % (2 * np.pi); m = r < RMAXSC
    ri = np.minimum((r[m] / RMAXSC * NR).astype(int), NR - 1); si = np.minimum((a[m] / (2 * np.pi) * NS).astype(int), NS - 1)
    D = np.zeros((NR, NS)); np.maximum.at(D, (ri, si), p[m, 2] + 3.0); D[D < 0] = 0          # heights above -3 m
    return D


def sc_distance(A, B):
    """Kim and Kim (2018): 1 - mean cosine similarity of non-empty columns, minimised over column shifts of B."""
    best = (np.inf, 0)
    for s in range(NS):
        Bs = np.roll(B, s, axis=1); na, nb = np.linalg.norm(A, axis=0), np.linalg.norm(Bs, axis=0); m = (na > 0) & (nb > 0)
        if m.sum() < 3:
            continue
        d = 1 - np.mean((A[:, m] * Bs[:, m]).sum(0) / (na[m] * nb[m]))
        if d < best[0]:
            best = (d, s)
    return best


def verify(args):
    """Relative pose of keyframe a's submap in keyframe b's frame (levelled frames converted back to LiDAR frames)."""
    a, b, shift = args; (pa, Ra), (pb, Rb) = _G["sub"][a], _G["sub"][b]
    T0 = np.eye(4); T0[:3, :3] = Rotation.from_euler("z", -2 * np.pi * shift / NS).as_matrix()
    S, Tt = RG.cloud(pa, 0.2), RG.cloud(pb, 0.2)
    Tg = RG.fpfh(S, Tt, seed=3001); best = None
    for Tinit in (Tg, T0):
        T1 = RG.reg.registration_icp(S, Tt, 1.0, Tinit, RG.reg.TransformationEstimationPointToPlane()).transformation
        T2 = RG.reg.registration_icp(S, Tt, 0.3, T1, RG.reg.TransformationEstimationPointToPlane()).transformation
        d = cKDTree(pb).query(pa @ T2[:3, :3].T + T2[:3, 3])[0]; fit = float((d < 0.2).mean())
        if best is None or fit > best[1]:
            best = (T2, fit)
    T, fit = best; La, Lb = np.eye(4), np.eye(4); La[:3, :3], Lb[:3, :3] = Ra, Rb
    return a, b, np.linalg.inv(Lb) @ T @ La, fit


def _init(sw_key, ts, Xs, sid, imu, sub=None):
    _G.update(sw=SP.Sweeps(sw_key), ts=ts, Xs=Xs, sid=sid, imu=imu, sub=sub)


def _sub(k):
    return k, submap(k)


def graph(Xk, loops, gnc, init=None):
    """Odometry factors from Xk, loop factors (a, b, pose of a in b's frame), initial values init (default Xk)."""
    init = Xk if init is None else init
    g = gtsam.NonlinearFactorGraph(); v = gtsam.Values(); nm = gtsam.noiseModel.Diagonal.Sigmas(SIG)
    g.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(Xk[0]), gtsam.noiseModel.Diagonal.Sigmas(np.r_[[1e-4] * 6])))
    for i in range(len(Xk)):
        v.insert(i, gtsam.Pose3(init[i]))
        if i:
            g.add(gtsam.BetweenFactorPose3(i - 1, i, gtsam.Pose3(np.linalg.inv(Xk[i - 1]) @ Xk[i]), nm))
    for a, b, T in loops:                                                      # T: pose of a in b's frame
        g.add(gtsam.BetweenFactorPose3(b, a, gtsam.Pose3(T), nm))
    if gnc:                                                                    # prior and odometry are known inliers (History)
        p = gtsam.GncLMParams(); p.setLossType(gtsam.GncLossType.TLS); p.setKnownInliers(list(range(len(Xk))))
        r = gtsam.GncLMOptimizer(g, v, p).optimize()
    else:
        r = gtsam.LevenbergMarquardtOptimizer(g, v).optimize()
    return np.array([r.atPose3(i).matrix() for i in range(len(Xk))])


def check_C1():
    rng = np.random.default_rng(30); n = 400; side = n // 16; Xt = []; T = np.eye(4)
    for i in range(n):
        Xt.append(T.copy()); step = np.eye(4); step[0, 3] = 1.0
        if (i + 1) % side == 0:
            step[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        T = T @ step
    Xt = np.array(Xt); Xo = [Xt[0]]
    for i in range(1, n):                                                       # odometry with 1 deg per side of drift
        D = np.linalg.inv(Xt[i - 1]) @ Xt[i]; E = np.eye(4); E[:3, :3] = Rotation.from_euler("z", 1.0 / side, degrees=True).as_matrix()
        Xo.append(Xo[-1] @ D @ E)
    loops = [(i, i - 4 * side, np.linalg.inv(Xt[i - 4 * side]) @ Xt[i]) for i in range(4 * side, n, 5)]
    Xg = graph(Xt, loops, True, init=np.array(Xo)); e = np.linalg.norm(Xg[:, :3, 3] - Xt[:, :3, 3], axis=1)
    return dict(poses=n, loops=len(loops), odometry_max_m=float(np.linalg.norm(np.array(Xo)[:, :3, 3] - Xt[:, :3, 3], axis=1).max()),
                max_error_m=float(e.max()), PASS=bool(e.max() <= 0.01))


def corrected(Xs, kf, Xk_new):
    out = np.empty_like(Xs); j = np.searchsorted(kf, np.arange(len(Xs)), "right") - 1
    for i in range(len(Xs)):
        k = kf[j[i]]; out[i] = Xk_new[j[i]] @ np.linalg.inv(Xs[k]) @ Xs[i]
    return out


def map_scores(sw, sid, ts, Xs, ref, survey, near):
    pts = []
    for i in range(1, len(ts), 5):
        p, tau = O.sweep_points(sw[sid[i]]); xi = O.log6(np.linalg.inv(Xs[i - 1]) @ Xs[i]) / (ts[i] - ts[i - 1])
        ps = O.deskew(p, tau, float(np.median(tau)), xi); pts.append(ps @ Xs[i][:3, :3].T + Xs[i][:3, 3])
    Tb = O.to_base(Xs); G = SP.interp(ref[0], ref[1], ts); ok = np.isfinite(G[:, 0, 0])
    R, t = O.umeyama(G[ok, :3, 3], Tb[ok, :3, 3]); M = O.voxel_down(np.vstack(pts) @ R.T + t, 0.1)
    # distances capped at 1 m: precision and recall at 5 and 10 cm are unchanged, and a map tens of metres off (cv)
    # no longer makes the unbounded queries take hours
    d_acc = cKDTree(survey).query(M, workers=-1, distance_upper_bound=1.0)[0]; d_cmp = cKDTree(M).query(near, workers=-1, distance_upper_bound=1.0)[0]
    s = scores(d_acc, d_cmp, (0.05, 0.1)); return dict(points=len(M), **{f"precision_{k}": v["precision"] for k, v in s["at"].items()},
                                                       **{f"recall_{k}": v["recall"] for k, v in s["at"].items()})


def main(out, traj, smoke, name):
    out = Path(out) / ("smoke" if smoke else "full") / name; out.mkdir(parents=True, exist_ok=True)
    ref = SP.tum(SP.seq_dir(KEY) / "processed/trajectory/gt-tum.txt"); sw = SP.Sweeps(KEY); imu = L.load_imu(KEY)
    tb, Tb = SP.tum(traj); Xs = Tb @ SP.T_BASE_LIDAR
    if smoke:                                                                   # the first 300 s: revisits begin at 180 s
        k = tb < tb[0] + 300; tb, Xs = tb[k], Xs[k]
    sid = np.searchsorted(sw.t, tb, "right") - 1                                  # the sweep that starts last at or before the pose time
    lag = tb - sw.t[sid]; assert np.all((lag > 0) & (lag < 0.1)), "pose times are not inside their sweeps"
    cfg = dict(traj=Path(traj).name, smoke=smoke, KF=[KF_D, KF_R], SC=[NR, NS, RMAXSC, SC_TH], GAP=GAP, INL=INL, SIG=SIG.tolist())
    with RunRecord(out, cfg, [SP.seq_dir(KEY) / "processed/trajectory/gt-tum.txt", SP.tls_path(KEY)]) as rec:
        res = dict(smoke=smoke, C1=check_C1()); print("C1", res["C1"], flush=True); t0 = time.time()
        kf = keyframes(tb, Xs); res["keyframes"] = len(kf); print("keyframes", len(kf), flush=True)
        with ProcessPoolExecutor(W, initializer=_init, initargs=(KEY, tb, Xs, sid, imu)) as pool:
            sub = dict(pool.map(_sub, kf.tolist(), chunksize=8))
        sc = {k: scan_context(sub[k][0]) for k in kf}; rk = {k: np.array([np.count_nonzero(r) / NS for r in sc[k]]) for k in kf}
        cand = []
        for n, k in enumerate(kf):
            prev = [j for j in kf[:n] if tb[k] - tb[j] >= GAP]
            if not prev:
                continue
            near = np.array(prev)[np.argsort([np.linalg.norm(rk[k] - rk[j]) for j in prev])[:10]]
            d = [(sc_distance(sc[k], sc[j]), j) for j in near]; (dist, shift), j = min(d, key=lambda x: x[0][0])
            if dist < SC_TH:
                cand.append((int(k), int(j), int(shift), float(dist)))
        res["candidates"] = len(cand); print("candidates", len(cand), round(time.time() - t0), "s", flush=True)
        with ProcessPoolExecutor(W, initializer=_init, initargs=(KEY, tb, Xs, sid, imu, sub)) as pool:
            ver = list(pool.map(verify, [(a, b, s) for a, b, s, _ in cand], chunksize=4))
        kidx = {int(k): n for n, k in enumerate(kf)}
        acc = [(kidx[a], kidx[b], T) for a, b, T, fit in ver if fit >= INL]; res["accepted"] = len(acc)
        G = SP.interp(ref[0], ref[1], tb) @ SP.T_BASE_LIDAR; errs = []
        for (a, b, T, fit) in ver:
            if fit >= INL and np.isfinite(G[a, 0, 0]) and np.isfinite(G[b, 0, 0]):
                errs.append(RG.err(np.linalg.inv(G[b]) @ G[a], T))
        e = np.array(errs).reshape(-1, 2)
        res["C2"] = dict(n=len(e), median_m=float(np.median(e[:, 0])) if len(e) else None, median_deg=float(np.median(e[:, 1])) if len(e) else None,
                         share_within_0_5m_5deg=float(((e[:, 0] <= 0.5) & (e[:, 1] <= 5)).mean()) if len(e) else None)
        res["C2"]["PASS"] = bool(len(e) and res["C2"]["median_m"] <= 0.05 and res["C2"]["median_deg"] <= 0.5 and res["C2"]["share_within_0_5m_5deg"] >= 0.95)
        print("accepted", len(acc), "C2", res["C2"], flush=True)
        Xk = Xs[kf]; Xg = graph(Xk, acc, True); Xl = graph(Xk, acc, False)
        rng = np.random.default_rng(3003); false = []
        while len(false) < 20:
            a, b = rng.integers(0, len(kf), 2)
            if np.linalg.norm(Xk[a, :3, 3] - Xk[b, :3, 3]) > 20:
                false.append((int(a), int(b), np.eye(4)))
        Xgf = graph(Xk, acc + false, True); Xlf = graph(Xk, acc + false, False)
        traj_out = {"odometry": Xs, "gnc": corrected(Xs, kf, Xg), "lm": corrected(Xs, kf, Xl), "gnc_false20": corrected(Xs, kf, Xgf), "lm_false20": corrected(Xs, kf, Xlf)}
        sc_ = {k: O.score(tb, O.to_base(X), ref) for k, X in traj_out.items()}
        res["C3"] = dict(ate_gnc=sc_["gnc"]["ate_m"], ate_gnc_false20=sc_["gnc_false20"]["ate_m"]); res["C3"]["PASS"] = bool(abs(res["C3"]["ate_gnc_false20"] - res["C3"]["ate_gnc"]) <= 0.1 * res["C3"]["ate_gnc"])
        res["C4"] = dict(poses_in=len(tb), poses_out=len(traj_out["gnc"]), PASS=bool(len(traj_out["gnc"]) == len(tb)))
        res["scores"] = {k: dict(ate_m=v["ate_m"], drift={L_: d["mean_t_pct"] for L_, d in v["drift"].items()}) for k, v in sc_.items()}
        print("C3", res["C3"], "C4", res["C4"], {k: round(v["ate_m"], 3) for k, v in sc_.items()}, flush=True)
        for k in ("odometry", "gnc"):
            Tb_ = O.to_base(traj_out[k]); np.savetxt(out / f"{k}-tum.txt", np.c_[tb, Tb_[:, :3, 3], Rotation.from_matrix(Tb_[:, :3, :3]).as_quat()], fmt="%.9f")
        survey = xyz(read_pcd(SP.tls_path(KEY))).astype(np.float64); Gp = SP.interp(ref[0], ref[1], tb); Gp = Gp[np.isfinite(Gp[:, 0, 0]), :3, 3]
        near = survey[cKDTree(Gp).query(survey, distance_upper_bound=15.0, workers=-1)[0] < 15.0]; near = O.voxel_down(near, 0.1)
        res["map"] = {k: map_scores(sw, sid, tb, traj_out[k], ref, survey, near) for k in ("odometry", "gnc")}
        print("map", res["map"], flush=True)
        res["loops"] = [dict(a=int(kf[a]), b=int(kf[b])) for a, b, _ in acc]
        np.savez_compressed(out / "loops.npz", kf=kf, t=tb[kf], Xk=Xk, gnc=Xg, loops=np.array([(a, b) for a, b, _ in acc]).reshape(-1, 2),
                            T=np.array([T for _, _, T in acc]).reshape(-1, 4, 4), fit=np.array([f for *_, f in ver]), cand=np.array([c[:2] for c in cand]).reshape(-1, 2)); res["seconds"] = time.time() - t0
        (out / "loops.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    if "--seq" in sys.argv:                                                     # another sequence, same settings (Chapter 40)
        KEY = sys.argv[sys.argv.index("--seq") + 1]
    a = [x for x in sys.argv[1:] if not x.startswith("--") and x != KEY]
    main(a[0], a[1], "--smoke" in sys.argv, sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else Path(a[1]).stem)
