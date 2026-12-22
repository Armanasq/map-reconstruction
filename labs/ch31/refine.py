"""Chapter 31.1-31.2: refine a trajectory against the map it makes.

    python -W error -m labs.ch31.refine OUT_DIR TRAJ_TUM [--smoke] [--name NAME] [--inject]

Input: an estimated trajectory (base frame, TUM). The walk is cut into 10 s blocks; even blocks make one map, odd
blocks the other, so that no sweep is registered to a map that holds its own points. Each iteration:
 1. every sweep is de-skewed with the trajectory's own twist between its neighbours and placed with its pose
 2. two maps (even and odd blocks), 0.1 m voxels, normals from 20 neighbours within 0.5 m (Open3D)
 3. every sweep (0.25 m voxels) is registered to the map of the other parity by point-to-plane ICP from its current
    pose, correspondences within 0.3 m, at most 30 iterations: to first order, a descent on the distance to the
    local planes of the other map, i.e. on its signed distance field (Section 31.2)
 4. the new poses replace the old ones
Three iterations. Nothing from the reference or the survey enters.

Checks, written before the first run:
 F1 (known answer, constructed; --inject) the reference trajectory with N(0, 2 cm) per axis and N(0, 0.2 deg) about
    each axis of independent error per sweep: after refinement, the median position error against the reference is
    at most half of the injected median, and the median rotation error at most half of the injected median
 F2 (accounting) every input pose gets a refined pose
Measures before and after: ATE and drift (Chapter 28's score), the median map thickness of Chapter 29 (0.5 m voxels
seen by at least 5 sweeps; every 10th sweep), and precision and recall at 5 and 10 cm against the survey (Chapter
30's protocol, every 5th sweep).
History: smoke F1 (reference + injected errors, 60 s, 600 sweeps): FAIL. Rotation halved (0.302 -> 0.150 deg) but
the position error grew (3.02 -> 4.65 cm; ATE 0.034 -> 0.058 m) while the thickness fell (47.3 -> 33.2 mm). F2 PASS.
Cause test diag_f1.py (H_gauge), rule in its docstring: refuted (4.08 cm after one rigid alignment, 3.29 cm per 10 s
block). diag_f1b.py (H_twist, every sweep de-skewed with the true poses' twist): refuted, 4.62 cm. diag_f1c.py
(H_degen, error along the weakest translation direction of each sweep's point-to-plane information): refuted, median
weakest/strongest eigenvalue 0.74 and 3.51 cm without the weakest component. diag_f1d.py (H_cost, refinement started
at the true poses): supported, the poses move to a median 4.38 cm / 0.139 deg from the truth and the map thins from
36.9 to 33.1 mm. The cost this refinement descends has its minimum away from the true poses; F1 stays failed (it
tests whether refinement recovers the truth, and it does not). The full run on a real trajectory then measures what
that bias does there; criteria and predictions unchanged.
Cause, 22 Dec. diag_f1e.py casts the same sweeps from exactly known poses into a mesh: F1 fails there too (3.02 -> 3.45 cm), so the reference
is not to blame; the refinement is. diag_f1g.py takes it apart (280 -> 210 sweeps, started at the truth): 2.50 cm off as published. With a sensor
that stands still during each sweep the same code is 0.70 cm off, and 0.10 cm with a Tukey loss on the point-to-plane distance: wrong matches
pulled the poses. With the real motion 1.21 cm are left: a constant twist does not describe a hand within 0.1 s. CH31_FIXED=1 uses: de-skewing
to the time of the pose (it was the median return time), the twist from both neighbours, finer voxels, the Tukey loss, five rounds. Judged on
synthetic sweeps of 300 to 360 s: 3.03 -> 1.84 cm, 1.52 needed: FAIL. diag_floor.py: with a constant twist per sweep the best rigid pose of a
sweep lies 2.8 cm from the pose at its middle, however good the map; a spline through the poses did not help (1.74 against 1.21 cm). The turning
inside a sweep has to be measured: GYRO de-skews with the walk's gyroscope, as Chapter 29 does.
Rule, written before the judging runs: with these settings F1, criterion unchanged, on synthetic sweeps of a stretch not used for the choice
(300 to 360 s), then on the real sweeps as before. Only the second is F1.
Result: exact truth 3.03 -> 0.34 cm, 0.300 -> 0.020 deg: holds. Real sweeps 3.02 -> 2.51 cm, 0.302 -> 0.124 deg: F1 FAIL on position. diag_judge.py: the
survey finds the refined poses and the reference equally good (28.3 and 28.4 mm).
Full walk with CH31_FIXED=1 on Chapter 30's loop-closed LiDAR-inertial trajectory. Predictions, written before the run: median thickness below the
30.6 mm of the reference poses; precision at 5 cm higher than before refinement; ATE within 10 % of the 0.125 m before it.
Answerability, before the first run: on Chapter 29's 600-sweep smoke stretch the LiDAR-inertial map was 25.4 mm thick
against 24.1 mm for the reference, a headroom of 1.3 mm; the full runs give the headroom of each candidate input. The
input is chosen by a rule fixed now: the Chapter 29 or 30 trajectory with the largest thickness headroom over the
reference on the full walk, reported with that headroom. Predictions (not checks): thickness falls by more than half
of the headroom; ATE changes by less than 10 %, because a map made from the trajectory carries its drift.
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation, Slerp

from labs.ch27 import register as RG
from labs.ch28 import odom as O
from labs.ch29 import lio as L
from labs.ch30 import loops as LP
from recon3d import spires as SP
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord

KEY = "kb04"; BLOCK = 10.0; VOX_MAP, VOX_SRC, MAXC, ITS, ROUNDS = 0.1, 0.25, 0.3, 30, 3
AT_POSE, CENTRAL, TUKEY, SPLINE, GYRO = False, False, 0.0, False, False             # False, False, 0 is the refinement published on 21 Dec
if os.environ.get("CH31_FIXED") == "1":                 # chosen on synthetic data with exact truth (diag_f1g.py), frozen before the runs that judge them
    AT_POSE, CENTRAL, GYRO, TUKEY, VOX_SRC, VOX_MAP, ROUNDS = True, True, True, 0.05, 0.10, 0.05, 5
W = int(os.environ.get("WORKERS", "8")); _G = {}


def sweep_world(i, ts, Xs, sid):
    """Sweep i de-skewed with the twist between poses i-1 and i (of _G["deskew"] if a diagnostic set it, else Xs)."""
    p, tau = O.sweep_points(_G["sw"][sid[i]]); t0 = float(ts[i]) if AT_POSE else float(np.median(tau)); j = max(i, 1); D = _G.get("deskew"); D = Xs if D is None else D
    if GYRO:                                            # turning within the sweep from the gyroscope, translation at the mean velocity of the neighbours
        tg, Rg = _G["gyro"]; k = np.searchsorted(tg, [min(tau.min(), ts[i]) - 0.01, max(tau.max(), ts[i]) + 0.01]); k = slice(max(k[0] - 1, 0), k[1] + 1); S_ = Slerp(tg[k], Rotation.from_matrix(Rg[k]))
        lo, hi = max(i - 1, 0), min(i + 1, len(ts) - 1); v = (D[hi][:3, 3] - D[lo][:3, 3]) @ D[i][:3, :3] / (ts[hi] - ts[lo])
        return (S_(ts[i]).inv() * S_(np.clip(tau, tg[k][0], tg[k][-1]))).apply(p) + (tau - ts[i])[:, None] * v
    if SPLINE:                                          # a smooth curve through nine poses instead of one constant twist
        from scipy.interpolate import CubicSpline
        from scipy.spatial.transform import RotationSpline
        w = np.arange(max(i - 4, 0), min(i + 5, len(ts))); w = w[np.abs(ts[w] - ts[i]) < 0.6]
        if len(w) >= 4:
            s = ts[w] - ts[i]; q = np.clip(tau - ts[i], s[0], s[-1]); R0, c0 = D[i][:3, :3], D[i][:3, 3]
            v = RotationSpline(s, Rotation.from_matrix(D[w][:, :3, :3]))(q).apply(p) + CubicSpline(s, D[w][:, :3, 3])(q); return (v - c0) @ R0
    lo, hi = (max(i - 1, 0), min(i + 1, len(ts) - 1)) if CENTRAL else (j - 1, j)
    xi = O.log6(np.linalg.inv(D[lo]) @ D[hi]) / (ts[hi] - ts[lo]); return O.deskew(p, tau, t0, xi)


def integrate(t, w):
    """Orientation of the LiDAR over time from angular rates w (n, 3) in its own axes, first one the identity. It drifts; only differences over 0.1 s are used."""
    R = np.empty((len(t), 3, 3)); R[0] = np.eye(3); d = Rotation.from_rotvec(0.5 * (w[1:] + w[:-1]) * np.diff(t)[:, None]).as_matrix()
    for k in range(len(d)):
        R[k + 1] = R[k] @ d[k]
    U, _, Vt = np.linalg.svd(R); return t, U @ Vt


def gyroscope(t0, t1):
    """integrate() of the walk's own gyroscope between two times, turned into the LiDAR's axes with the calibration."""
    t, _, w = SP.imu(KEY); k = (t > t0 - 1) & (t < t1 + 1); return integrate(t[k], w[k] @ L.T_LIDAR_IMU[:3, :3].T)


def _local(i):
    return i, O.voxel_down(sweep_world(i, _G["ts"], _G["Xs"], _G["sid"]), VOX_MAP)


def _init(ts, Xs, sid, maps=None):
    _G.update(sw=SP.Sweeps(KEY), ts=ts, Xs=Xs, sid=sid, maps=maps)


def _reopen():
    """Worker start: the maps and poses come with the fork; the sweep reader (an open zip file) is opened anew."""
    _G["sw"] = SP.Sweeps(KEY)


def _register(i):
    p = O.voxel_down(sweep_world(i, _G["ts"], _G["Xs"], _G["sid"]), VOX_SRC)
    tgt = _G["maps"][1 - _G["par"][i]]; src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p))
    r = RG.reg.registration_icp(src, tgt, MAXC, _G["Xs"][i], RG.reg.TransformationEstimationPointToPlane(RG.reg.TukeyLoss(k=TUKEY)) if TUKEY else RG.reg.TransformationEstimationPointToPlane(),
                                RG.reg.ICPConvergenceCriteria(max_iteration=ITS))
    return i, r.transformation, r.fitness


def build_maps(ts, Xs, sid, par):
    with ProcessPoolExecutor(W, initializer=_init, initargs=(ts, Xs, sid)) as pool:
        loc = dict(pool.map(_local, range(len(ts)), chunksize=16))
    maps = []
    for q in (0, 1):
        pts = np.vstack([loc[i] @ Xs[i][:3, :3].T + Xs[i][:3, 3] for i in range(len(ts)) if par[i] == q])
        c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(O.voxel_down(pts, VOX_MAP)))
        c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.5, max_nn=20)); maps.append(c)
    return maps


def refine(ts, Xs, sid, log=print):
    par = (np.floor((ts - ts[0]) / BLOCK).astype(int) % 2); hist = []
    for it in range(ROUNDS):
        maps = build_maps(ts, Xs, sid, par); t0 = time.time()
        _G.update(ts=ts, Xs=Xs, sid=sid, maps=maps, par=par)                      # inherited by the forked workers
        with ProcessPoolExecutor(W, mp_context=__import__("multiprocessing").get_context("fork"), initializer=_reopen) as pool:
            out = dict((i, (T, f)) for i, T, f in pool.map(_register, range(len(ts)), chunksize=16))
        Xn = np.array([out[i][0] for i in range(len(ts))]); step = [RG.err(Xs[i], Xn[i]) for i in range(len(ts))]
        hist.append(dict(round=it + 1, map_points=[len(m.points) for m in maps], median_step_m=float(np.median([s[0] for s in step])),
                         median_step_deg=float(np.median([s[1] for s in step])), median_fitness=float(np.median([out[i][1] for i in out])),
                         seconds=round(time.time() - t0, 1)))
        log("round", hist[-1], flush=True); Xs = Xn
    return Xs, hist


def thickness(ts, Xs, sid):
    kept = []
    _init(ts, Xs, sid)
    for i in range(0, len(ts), 10):
        kept.append((O.voxel_down(sweep_world(i, ts, Xs, sid), 0.05), Xs[i]))
    return L.sharpness(kept)


def inject(Xs, seed=3110):
    rng = np.random.default_rng(seed); n = len(Xs); E = np.repeat(np.eye(4)[None], n, 0)
    E[:, :3, :3] = Rotation.from_rotvec(np.radians(rng.normal(0, 0.2, (n, 3)))).as_matrix(); E[:, :3, 3] = rng.normal(0, 0.02, (n, 3))
    return Xs @ E


def pose_errors(A_, B_):
    e = np.array([RG.err(a, b) for a, b in zip(A_, B_)]); return float(np.median(e[:, 0])), float(np.median(e[:, 1]))


def main(out, traj, smoke, name, inj):
    out = Path(out) / ("smoke" if smoke else "full") / name; out.mkdir(parents=True, exist_ok=True)
    ref = SP.tum(SP.seq_dir(KEY) / "processed/trajectory/gt-tum.txt"); sw = SP.Sweeps(KEY); _G["sw"] = sw
    if inj:                                                                       # F1: the reference with known errors
        ok = np.nonzero(np.isfinite(SP.interp(ref[0], ref[1], sw.t + 0.1)[:, 0, 0]) & np.isfinite(SP.interp(ref[0], ref[1], sw.t)[:, 0, 0]))[0]
        tb = sw.t[ok] + 0.05; Tb = SP.interp(ref[0], ref[1], tb)
    else:
        tb, Tb = SP.tum(traj)
    if smoke:
        k = (tb >= tb[0] + 100) & (tb < tb[0] + 160); tb, Tb = tb[k], Tb[k]
    Xs = Tb @ SP.T_BASE_LIDAR; sid = np.searchsorted(sw.t, tb, "right") - 1
    lag = tb - sw.t[sid]; assert np.all((lag > 0) & (lag < 0.1)), "pose times are not inside their sweeps"
    cfg = dict(traj="reference+injected" if inj else Path(traj).name, smoke=smoke, block=BLOCK, vox=[VOX_MAP, VOX_SRC], maxc=MAXC, its=ITS, rounds=ROUNDS, at_pose=AT_POSE, central=CENTRAL, tukey=TUKEY, gyro=GYRO)
    with RunRecord(out, cfg, [SP.seq_dir(KEY) / "processed/trajectory/gt-tum.txt"]) as rec:
        res = dict(poses=len(tb), inject=inj); t0 = time.time()
        if GYRO:
            _G["gyro"] = gyroscope(tb[0], tb[-1])
        X0 = inject(Xs) if inj else Xs
        Xr, res["rounds"] = refine(tb, X0, sid)
        res["F2"] = dict(poses_in=len(tb), poses_out=len(Xr), PASS=bool(len(Xr) == len(tb)))
        np.savez_compressed(out / "poses.npz", t=tb, start=X0, refined=Xr, **({"truth": Xs} if inj else {}))
        if inj:
            b, a = pose_errors(Xs, X0), pose_errors(Xs, Xr)
            res["F1"] = dict(injected_median_m=b[0], injected_median_deg=b[1], refined_median_m=a[0], refined_median_deg=a[1], PASS=bool(a[0] <= b[0] / 2 and a[1] <= b[1] / 2))
            print("F1", res["F1"], flush=True)
        for nm, X in (("before", X0), ("after", Xr)):
            s = O.score(tb, O.to_base(X), ref); res[nm] = dict(ate_m=s["ate_m"], drift_100_pct=s["drift"]["100"]["mean_t_pct"] if len(tb) > 2000 else None,
                                                             thickness_mm=thickness(tb, X, sid)["median_mm"])
            print(nm, res[nm], flush=True)
        if not inj:
            survey = xyz(read_pcd(SP.tls_path(KEY))).astype(np.float64); Gp = SP.interp(ref[0], ref[1], tb); Gp = Gp[np.isfinite(Gp[:, 0, 0]), :3, 3]
            from scipy.spatial import cKDTree
            near = survey[cKDTree(Gp).query(survey, distance_upper_bound=15.0, workers=-1)[0] < 15.0]; near = O.voxel_down(near, 0.1)
            for nm, X in (("before", X0), ("after", Xr)):
                res[nm]["map"] = LP.map_scores(sw, sid, tb, X, ref, survey, near); print(nm, "map", res[nm]["map"], flush=True)
            Tb_ = O.to_base(Xr); np.savetxt(out / "refined-tum.txt", np.c_[tb, Tb_[:, :3, 3], Rotation.from_matrix(Tb_[:, :3, :3]).as_quat()], fmt="%.9f")
        res["seconds"] = time.time() - t0; (out / "refine.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    nm = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else ("inject" if "--inject" in sys.argv else Path(a[1]).stem)
    if "--name" in sys.argv:
        a = [x for x in a if x != nm]
    main(a[0], a[1] if len(a) > 1 else None, "--smoke" in sys.argv, nm, "--inject" in sys.argv)
