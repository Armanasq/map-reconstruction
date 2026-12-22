"""Chapter 29: LiDAR-inertial odometry on Keble College 04, Chapter 28's odometry with the IMU added.

    python -W error -m labs.ch29.lio OUT_DIR [--smoke] [--variant lio,lio_cv] [--ch28 CH28_RUN_DIR]

Inputs: the raw sweeps and raw/imu.csv (400 Hz, IMU frame), the calibration T_BASE_IMU and T_BASE_LIDAR, and the noise
densities of calibration/imu.yaml. Nothing from the reference trajectory enters an estimate; it is read afterwards to
score, and by check L1.

The estimator (loosely coupled, Section 29.3): one state per sweep at the sweep's median time t_k, pose of the LiDAR
frame in a gravity-aligned world W, velocity, and IMU biases. Between states, a CombinedImuFactor of gtsam's
preintegration (Forster et al. 2017) with the IMU frame placed by body_P_sensor = T_LIDAR_IMU. For each sweep:
 1. predict the state at t_k from the previous estimate with the preintegrated IMU
 2. de-skew: the LiDAR pose at every IMU sample within the sweep from the same prediction, interpolated to each
    point's time (variant lio); or the constant twist of the predicted motion (variant lio_cv, isolating 29.4)
 3. register the de-skewed sweep to the local map from the predicted pose (Chapter 28's register, unchanged)
 4. add the registered pose as a prior factor (sigmas 2 cm, 0.2 deg) and the IMU factor; update iSAM2
 5. add the de-skewed sweep to the map at the updated pose (the de-skewing is relative to t_k, so the update does
    not change it)
Start: W's z axis from the mean specific force over the first 0.5 s (the walk never stands still: Chapter 8), yaw 0,
velocity 0 with a 1 m/s prior, biases 0 with priors of 0.01 rad/s and 0.2 m/s^2.

Checks, written before the first run:
 L1 (known answer, independent sensor against the reference) the gyro, rotated into the LiDAR frame with the
    calibration and integrated over each sweep interval, gives the reference's relative rotation per sweep (also in the
    LiDAR frame) to a median of 0.1 deg over the scored sweeps
 L2 (two independent implementations) this file's own preintegration of one real sweep interval (Section 29.1, zero
    bias, Euler steps at the IMU samples) equals gtsam's deltaRij, deltaVij, deltaPij to 1e-6 relative
 L3 (known answer, constructed) one real sweep as a rigid scene, scanned along a known path that turns at up to
    90 deg/s (yaw 1.5 rad/s amplitude at 0.5 Hz) while moving at 1.2 m/s, with per-point motion; a synthetic IMU from the
    same path with the imu.yaml white noise and constant biases (0.004 rad/s, 0.1 m/s^2), 50 sweeps: lio ends within
    5 cm and 0.5 deg of the known final pose
 L4 (accounting) every sweep with at least 1,000 returns gets a pose
Map sharpness, defined before the first run: every 10th scored sweep, de-skewed and placed as the variant places it,
accumulated into 0.5 m voxels; for voxels with at least 30 points from at least 5 sweeps, the thickness
sqrt(smallest eigenvalue of the covariance); reported as the median, also for the reference poses with the reference
de-skewing (the floor).
Predictions (not checks): full-walk ATE of lio below 1 m (Chapter 28: cv 29.8 m); 100 m drift lio < lio_cv < cv; lio's
map sharper than cv's.
History: the first smoke run passed L1 (median 0.038 deg) and L2 (5e-9) and stopped in L3 at the first iSAM2 update
("indeterminate linear system near b0"). Tests: the same first graph has a full-rank Jacobian (30 of 30, singular
values 3.5 to 5.4e5) and solves in batch (Levenberg-Marquardt); iSAM2 with its default Cholesky factorisation fails on
it and iSAM2 with QR solves it. iSAM2 now uses QR.
L3 then failed (6.3 cm, 0.064 deg; criterion 5 cm). Cause test diag_l3.py, rule in its docstring: the start velocity
(0 m/s, against 1.2 m/s on the path). Supported: with the true start velocity the error is 2.0 cm. The estimator now
takes its start velocity from the data: the next sweep registered to the first without de-skewing (start_velocity),
prior sigma 0.3 m/s. L3's criterion is unchanged.
Answerability: the expected effects (metres of ATE, centimetres of thickness) are far above the reference's 1-2 cm
and the standard error of a median over thousands of voxels; variant differences per 100 m segment are judged with
Chapter 28's paired block bootstrap.
"""
import json, os, sys, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import gtsam
from gtsam.symbol_shorthand import B, V, X
from scipy.spatial.transform import Rotation, Slerp

from labs.ch28 import odom as O
from recon3d import spires as SP
from recon3d.runrec import RunRecord

KEY = "kb04"; G = 9.81
T_LIDAR_IMU = np.linalg.inv(SP.T_BASE_LIDAR) @ SP.T_BASE_IMU
SIG_POSE = np.r_[np.radians([0.2] * 3), [0.02] * 3]                    # gtsam Pose3 tangent: rotation first


def imu_noise():
    """Densities of calibration/imu.yaml (continuous time)."""
    import yaml
    c = yaml.safe_load((SP.seq_dir(KEY).parent.parent / "calibration/imu.yaml").read_text())
    return c["gyroscope_noise_density"], c["accelerometer_noise_density"], c["gyroscope_random_walk"], c["accelerometer_random_walk"]


def params(dens=None):
    gn, an, gw, aw = imu_noise() if dens is None else dens
    p = gtsam.PreintegrationCombinedParams.MakeSharedU(G)
    p.setGyroscopeCovariance(gn ** 2 * np.eye(3)); p.setAccelerometerCovariance(an ** 2 * np.eye(3))
    p.setBiasOmegaCovariance(gw ** 2 * np.eye(3)); p.setBiasAccCovariance(aw ** 2 * np.eye(3))
    p.setIntegrationCovariance(1e-8 * np.eye(3)); p.setBodyPSensor(gtsam.Pose3(T_LIDAR_IMU))
    return p


def load_imu(key=None):
    x = np.loadtxt(SP.seq_dir(key or KEY) / "raw/imu.csv", delimiter=",", skiprows=1)
    return x[:, 0] + 1e-9 * x[:, 1], x[:, 2:5], x[:, 5:8]                  # t, specific force, angular rate (IMU frame)


def samples(t, a, w, t0, t1):
    """IMU samples covering [t0, t1]: (times, acc, gyro, dt) with the first and last steps cut at t0 and t1."""
    i0 = max(np.searchsorted(t, t0, "right") - 1, 0); i1 = np.searchsorted(t, t1)
    tt = np.r_[t0, t[i0 + 1:i1], t1]; dt = np.diff(tt); k = dt > 0                 # repeated time stamps give no step
    return tt[:-1][k], a[i0:i0 + len(dt)][k], w[i0:i0 + len(dt)][k], dt[k]


def own_preintegration(acc, gyr, dt):
    """Section 29.1 in the IMU frame, zero bias: Delta R, Delta v, Delta p by Euler steps (Forster et al. 2017, eq. 33)."""
    R = np.eye(3); v = np.zeros(3); p = np.zeros(3)
    for a_, w_, d in zip(acc, gyr, dt):
        p = p + v * d + 0.5 * (R @ a_) * d * d; v = v + (R @ a_) * d; R = R @ Rotation.from_rotvec(w_ * d).as_matrix()
    return R, v, p


def gravity_start(t, a, t0):
    """Rotation of the LiDAR frame in W from the mean specific force over 0.5 s (W's z along it), yaw 0."""
    k = (t >= t0) & (t < t0 + 0.5); f = T_LIDAR_IMU[:3, :3] @ a[k].mean(0); f /= np.linalg.norm(f)
    R, _ = Rotation.align_vectors([[0, 0, 1.0]], [f]); return R.as_matrix()


class LIO:
    def __init__(self, t0, R0, dens=None, v0=None, sv0=1.0, tilt0=None, relative=False):
        # tilt0 (rad) and relative are for diag_prior.py; the defaults are the published estimator
        self.relative = relative; first = gtsam.noiseModel.Diagonal.Sigmas(np.r_[[1e-3] * 3, [1e-3] * 3])
        if tilt0:                                                                # loose across the vertical, as before along it
            up = np.asarray(R0).T @ [0, 0, 1.0]; S = np.eye(6) * 1e-6; S[:3, :3] = tilt0 ** 2 * (np.eye(3) - np.outer(up, up)) + 1e-6 * np.outer(up, up)
            first = gtsam.noiseModel.Gaussian.Covariance(S)
        self.p = params(dens); prm = gtsam.ISAM2Params(); prm.setFactorization("QR"); self.isam = gtsam.ISAM2(prm); self.k = 0; self.t = t0
        g = gtsam.NonlinearFactorGraph(); v = gtsam.Values(); P0 = gtsam.Pose3(gtsam.Rot3(R0), np.zeros(3))
        g.add(gtsam.PriorFactorPose3(X(0), P0, first))
        v0 = np.zeros(3) if v0 is None else np.asarray(v0, float)
        g.add(gtsam.PriorFactorVector(V(0), v0, gtsam.noiseModel.Isotropic.Sigma(3, sv0)))
        g.add(gtsam.PriorFactorConstantBias(B(0), gtsam.imuBias.ConstantBias(), gtsam.noiseModel.Diagonal.Sigmas(np.r_[[0.2] * 3, [0.01] * 3])))
        v.insert(X(0), P0); v.insert(V(0), v0); v.insert(B(0), gtsam.imuBias.ConstantBias())
        self.isam.update(g, v); self.nav = gtsam.NavState(P0, v0); self.bias = gtsam.imuBias.ConstantBias()

    def predict(self, imu, t1, t_end):
        """Preintegration and predicted state at t1 (for the factor), and LiDAR poses at the IMU sample times from the
        last state to t_end >= t1 (for de-skewing the whole sweep)."""
        tt, a, w, dt = samples(*imu, self.t, t1); pim = gtsam.PreintegratedCombinedMeasurements(self.p, self.bias)
        for ai, wi, d in zip(a, w, dt):
            pim.integrateMeasurement(ai, wi, d)
        tt, a, w, dt = samples(*imu, self.t, max(t_end, t1)); q = gtsam.PreintegratedCombinedMeasurements(self.p, self.bias)
        ts, Ts = [self.t], [self.nav.pose().matrix()]
        for ti, ai, wi, d in zip(tt, a, w, dt):
            q.integrateMeasurement(ai, wi, d); ts.append(ti + d); Ts.append(q.predict(self.nav, self.bias).pose().matrix())
        return pim, pim.predict(self.nav, self.bias), np.array(ts), np.array(Ts)

    def update(self, pim, T_reg, t1, guess):
        k = self.k + 1; g = gtsam.NonlinearFactorGraph(); v = gtsam.Values()
        g.add(gtsam.CombinedImuFactor(X(k - 1), V(k - 1), X(k), V(k), B(k - 1), B(k), pim))
        N = gtsam.noiseModel.Diagonal.Sigmas(SIG_POSE)
        if self.relative:
            g.add(gtsam.BetweenFactorPose3(X(k - 1), X(k), self.nav.pose().between(gtsam.Pose3(T_reg)), N))
        else:
            g.add(gtsam.PriorFactorPose3(X(k), gtsam.Pose3(T_reg), N))
        v.insert(X(k), guess.pose()); v.insert(V(k), guess.velocity()); v.insert(B(k), self.bias)
        self.isam.update(g, v); e = self.isam.calculateEstimate()
        self.nav = gtsam.NavState(e.atPose3(X(k)), e.atVector(V(k))); self.bias = e.atConstantBias(B(k)); self.k = k; self.t = t1


def poses_at(ts, Ts, tq):
    """LiDAR poses at times tq from poses at ts (slerp, linear; clamped at the ends)."""
    tq = np.clip(tq, ts[0], ts[-1]); R = Slerp(ts, Rotation.from_matrix(Ts[:, :3, :3]))(tq).as_matrix()
    out = np.tile(np.eye(4), (len(tq), 1, 1)); out[:, :3, :3] = R
    for c in range(3):
        out[:, c, 3] = np.interp(tq, ts, Ts[:, c, 3])
    return out


def deskew_imu(p, tau, t0, ts, Ts):
    """Points into the LiDAR frame at t0, with the poses Ts at ts (IMU-propagated)."""
    T0 = poses_at(ts, Ts, np.array([t0]))[0]; Tp = np.linalg.inv(T0) @ poses_at(ts, Ts, tau)
    return np.einsum("nij,nj->ni", Tp[:, :3, :3], p) + Tp[:, :3, 3]


def start_velocity(sw, idx, n, R0, t0):
    """Start velocity from the data (History, L3): the next sweep registered to this one, without de-skewing, from the
    identity; displacement over time, in W. Prior sigma 0.3 m/s."""
    p0, _ = O.sweep_points(sw[idx[n]]) if not isinstance(sw, list) else sw[idx[n]]
    for m in range(n + 1, min(n + 5, len(idx))):
        p1, tau1 = O.sweep_points(sw[idx[m]]) if not isinstance(sw, list) else sw[idx[m]]
        if len(p1) >= 1000:
            M = O.Map(); M.add(O.voxel_down(p0, O.VOX_S), np.zeros(3))
            X1, _ = O.register(O.voxel_down(p1, O.VOX_S), M, np.eye(4))
            return dict(v0=R0 @ X1[:3, 3] / (float(np.median(tau1)) - t0), sv0=0.3)
    return {}


def run(variant, idx, sw, imu, log=print, keep=None, start=None):
    """LiDAR-inertial odometry over sweeps idx. sw: Sweeps or list of (points, times). Returns times, LiDAR poses in W."""
    M = O.Map(); Xs, ts_out = [], []; lio = None; ITS = []
    for n, i in enumerate(idx):
        p, tau = O.sweep_points(sw[i]) if not isinstance(sw, list) else sw[i]
        if len(p) < 1000:
            continue
        t0 = float(np.median(tau))
        if lio is None:                                                      # first sweep: start, no registration
            R0 = gravity_start(*imu[:2], t0); kw = start(R0) if start else start_velocity(sw, idx, n, R0, t0)
            lio = LIO(t0, R0, **kw); X_ = lio.nav.pose().matrix(); src = O.voxel_down(p, O.VOX_S); its = 0
        else:
            pim, pred, tsI, TsI = lio.predict(imu, t0, float(tau.max())); Xp = pred.pose().matrix()
            if variant == "lio":
                ps = deskew_imu(p, tau, t0, tsI, TsI)
            else:                                                            # lio_cv: constant twist of the predicted motion
                xi = O.log6(np.linalg.inv(Xs[-1]) @ Xp) / (t0 - ts_out[-1]); ps = O.deskew(p, tau, t0, xi)
            X_, its = O.register(O.voxel_down(ps, O.VOX_S), M, Xp)
            lio.update(pim, X_, t0, pred); X_ = lio.nav.pose().matrix()
            src = O.voxel_down(ps, O.VOX_S)
        if keep is not None and n % 10 == 0:                                 # for the sharpness measure
            keep.append((O.voxel_down(ps if lio.k else p, 0.05), X_))
        M.add(src @ X_[:3, :3].T + X_[:3, 3], X_[:3, 3]); Xs.append(X_); ts_out.append(t0); ITS.append(its)
        if n % 500 == 0:
            log(variant, n, len(idx), "iters", its, "map", len(M.pts), "bias_g", np.round(lio.bias.gyroscope(), 4), flush=True)
    run.iters = ITS; run.last = lio
    return np.array(ts_out), np.array(Xs)


# ---------------------------------------------------------------- checks
def check_L1(sw, idx, imu, ref):
    """Gyro (LiDAR frame) integrated over consecutive sweep times against the reference's relative rotation."""
    t, a, w = imu; R_LI = T_LIDAR_IMU[:3, :3]; tk = np.asarray(sw.t)[idx]
    GL = SP.interp(ref[0], ref[1], tk) @ SP.T_BASE_LIDAR; err = []
    for i in range(len(tk) - 1):
        if not np.isfinite(GL[i:i + 2, 0, 0]).all():
            continue
        tt, _, ww, dt = samples(t, a, w, tk[i], tk[i + 1]); R = np.eye(3)
        for wi, d in zip(ww, dt):
            R = R @ Rotation.from_rotvec(R_LI @ wi * d).as_matrix()
        Rr = (np.linalg.inv(GL[i]) @ GL[i + 1])[:3, :3]
        err.append(np.degrees(Rotation.from_matrix(Rr.T @ R).magnitude()))
    e = np.array(err); return dict(n=len(e), median_deg=float(np.median(e)), p90_deg=float(np.percentile(e, 90)), PASS=bool(np.median(e) <= 0.1))


def check_L2(imu, t0):
    t, a, w = imu; tt, aa, ww, dt = samples(t, a, w, t0, t0 + 0.1)
    R, v, p = own_preintegration(aa, ww, dt)
    pp = gtsam.PreintegrationCombinedParams.MakeSharedU(G); pim = gtsam.PreintegratedCombinedMeasurements(pp, gtsam.imuBias.ConstantBias())
    for ai, wi, d in zip(aa, ww, dt):
        pim.integrateMeasurement(ai, wi, d)
    rel = lambda x, y: float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-12))
    r = dict(samples=len(dt), dR=rel(R, pim.deltaRij().matrix()), dv=rel(v, pim.deltaVij()), dp=rel(p, pim.deltaPij()))
    r["PASS"] = bool(max(r["dR"], r["dv"], r["dp"]) <= 1e-6); return r


def synthetic(sw, i, seed=29, start=None):
    """L3: one real sweep as the world, a fast-turning known path, per-point motion, a synthetic IMU."""
    p, tau = O.sweep_points(sw[i]); tau = tau - tau.min(); world = p.copy(); rng = np.random.default_rng(seed)
    A, f, vel = 1.5, 0.5, 1.2                                                # yaw rate A sin(2 pi f t), speed along x
    psi = lambda t: -A / (2 * np.pi * f) * np.cos(2 * np.pi * f * t) + A / (2 * np.pi * f)
    def pose(t):
        t = np.atleast_1d(t); T = np.tile(np.eye(4), (len(t), 1, 1))
        T[:, :3, :3] = Rotation.from_euler("z", psi(t)[:, None]).as_matrix(); T[:, 0, 3] = vel * t; return T
    seq = []
    for k in range(50):
        tk = k * 0.1 + tau; T = pose(tk)
        seq.append((np.einsum("nji,nj->ni", T[:, :3, :3], world - T[:, :3, 3]), tk))
    ti = np.arange(-0.6, 5.2, 1 / 400); r = T_LIDAR_IMU[:3, 3]; R_LI = T_LIDAR_IMU[:3, :3]; h = 1e-3
    pI = lambda t: pose(t)[:, :3, 3] + np.einsum("nij,j->ni", pose(t)[:, :3, :3], r)
    acc_w = (pI(ti + h) - 2 * pI(ti) + pI(ti - h)) / h ** 2; RW = pose(ti)[:, :3, :3]
    f_L = np.einsum("nji,nj->ni", RW, acc_w + [0, 0, G]); a_I = f_L @ R_LI                 # R_LI^T f_L, row-wise
    w_L = np.c_[np.zeros((len(ti), 2)), A * np.sin(2 * np.pi * f * ti)]; w_I = w_L @ R_LI
    gn, an, _, _ = imu_noise()
    a_I = a_I + [0.1, 0.1, 0.1] + rng.normal(0, an * np.sqrt(400), a_I.shape)
    w_I = w_I + [0.004, 0.004, 0.004] + rng.normal(0, gn * np.sqrt(400), w_I.shape)
    ts, Xs = run("lio", list(range(50)), seq, (ti, a_I, w_I), log=lambda *a, **k: None, start=start)
    Tt = pose(ts); E = np.linalg.inv(np.linalg.inv(Tt[0]) @ Tt[-1]) @ (np.linalg.inv(Xs[0]) @ Xs[-1])
    e_t = float(np.linalg.norm(E[:3, 3])); e_r = float(np.degrees(Rotation.from_matrix(E[:3, :3]).magnitude()))
    cv_t, cv_X = O.run("cv", list(range(50)), seq, log=lambda *a, **k: None)
    Ec = np.linalg.inv(np.linalg.inv(Tt[0]) @ Tt[-1]) @ (np.linalg.inv(cv_X[0]) @ cv_X[-1])
    return dict(final_t_m=e_t, final_r_deg=e_r, max_yaw_rate_deg_s=float(np.degrees(A)), PASS=bool(e_t < 0.05 and e_r < 0.5),
                cv_final_t_m=float(np.linalg.norm(Ec[:3, 3])), cv_final_r_deg=float(np.degrees(Rotation.from_matrix(Ec[:3, :3]).magnitude())))


def sharpness(kept):
    """Median thickness of 0.5 m voxels with >= 30 points from >= 5 sweeps; kept: list of (points, LiDAR pose)."""
    pts = np.vstack([q @ X_[:3, :3].T + X_[:3, 3] for q, X_ in kept]); sid = np.concatenate([np.full(len(q), k) for k, (q, _) in enumerate(kept)])
    key = np.floor(pts / 0.5).astype(np.int64); _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    o = np.argsort(inv, kind="stable"); starts = np.r_[0, np.cumsum(cnt)[:-1]]; th = []
    for v in np.nonzero(cnt >= 30)[0]:
        sel = o[starts[v]:starts[v] + cnt[v]]
        if len(np.unique(sid[sel])) < 5:
            continue
        th.append(np.sqrt(max(np.linalg.eigvalsh(np.cov(pts[sel].T))[0], 0.0)))
    th = np.array(th); return dict(voxels=len(th), median_mm=1e3 * float(np.median(th)), p75_mm=1e3 * float(np.percentile(th, 75)))


def kept_from_trajectory(sw, idx, ts, Xs, mode, ref=None):
    """Every 10th sweep of a Chapter 28 trajectory, de-skewed as that variant maps it (cv: final twist; reference)."""
    out = []; tpos = {} if ts is None else {round(float(t), 6): k for k, t in enumerate(ts)}
    for n, i in enumerate(idx):
        if n % 10:
            continue
        p, tau = O.sweep_points(sw[i]); t0 = float(np.median(tau)); k = tpos.get(round(t0, 6))
        if (k is None and mode != "reference") or len(p) < 1000:
            continue
        if mode == "reference":
            G = SP.interp(ref[0], ref[1], tau) @ SP.T_BASE_LIDAR; G0 = SP.interp(ref[0], ref[1], [t0])[0] @ SP.T_BASE_LIDAR
            if not np.isfinite(G).all() or not np.isfinite(G0).all():
                continue
            rel = np.linalg.inv(G0) @ G; ps = np.einsum("nij,nj->ni", rel[:, :3, :3], p) + rel[:, :3, 3]; X_ = G0
        else:
            xi = O.log6(np.linalg.inv(Xs[k - 1]) @ Xs[k]) / (ts[k] - ts[k - 1]) if k else None
            ps = O.deskew(p, tau, t0, xi); X_ = Xs[k]
        out.append((O.voxel_down(ps, 0.05), X_))
    return out


def main(out, smoke, variants, ch28=None, key=KEY):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True)
    ref = SP.tum(SP.seq_dir(key) / "processed/trajectory/gt-tum.txt"); sw = SP.Sweeps(key); imu = load_imu(key)
    ok = np.nonzero(np.isfinite(SP.interp(ref[0], ref[1], sw.t)[:, 0, 0]))[0]
    idx = list(range(ok[0], ok[0] + 600)) if smoke else list(range(ok[0], len(sw)))
    cfg = dict(seq=key, smoke=smoke, variants=variants, SIG_POSE=SIG_POSE.tolist(), first=int(idx[0]), n=len(idx), odom=dict(VOX_S=O.VOX_S, MAXD=O.MAXD, HUBER=O.HUBER, ITERS=O.ITERS, HOLD=O.HOLD))
    with RunRecord(out / "_".join(variants), cfg, [SP.seq_dir(key) / "processed/trajectory/gt-tum.txt", SP.seq_dir(key) / "raw/imu.csv"]) as rec:
        res = {}
        if "lio" in variants:
            res["L1"] = check_L1(sw, idx, imu, ref); print("L1", res["L1"], flush=True)
            res["L2"] = check_L2(imu, float(sw.t[idx[len(idx) // 2]])); print("L2", res["L2"], flush=True)
            res["L3"] = synthetic(sw, int(idx[len(idx) // 2])); print("L3", res["L3"], flush=True)
        for v in variants:
            t0 = time.time(); kept = []; ts, Xs = run(v, idx, sw, imu, keep=kept); Tb = O.to_base(Xs)
            np.savetxt(out / f"{v}-tum.txt", np.c_[ts, Tb[:, :3, 3], Rotation.from_matrix(Tb[:, :3, :3]).as_quat()], fmt="%.9f")
            sc = O.score(ts, Tb, ref); expect = sum(1 for i in idx if len(O.sweep_points(sw[i])[0]) >= 1000) if smoke else None
            res[v] = dict(score=sc, seconds=time.time() - t0, poses=len(ts), L4_expected=expect, L4=None if expect is None else bool(expect == len(ts)),
                          iterations=dict(median=float(np.median(run.iters)), at_cap=int(sum(i >= O.ITERS for i in run.iters))), sharpness=sharpness(kept))
            print(v, "ATE", round(sc["ate_m"], 3), {L: (round(d["mean_t_pct"], 2) if d["mean_t_pct"] is not None else None) for L, d in sc["drift"].items()},
                  "sharpness", res[v]["sharpness"], "s", round(time.time() - t0), flush=True)
        if ch28 is not None and "lio" in variants:                             # sharpness of the baselines, same measure
            res["sharpness_reference"] = sharpness(kept_from_trajectory(sw, idx, None, None, "reference", ref))
            tc, Tc = SP.tum(Path(ch28) / "cv-tum.txt")
            res["sharpness_ch28_cv"] = sharpness(kept_from_trajectory(sw, idx, tc, Tc @ SP.T_BASE_LIDAR, "cv"))
            print("sharpness reference", res["sharpness_reference"], "ch28 cv", res["sharpness_ch28_cv"], flush=True)
        (out / f"lio_{'_'.join(variants)}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    vs = sys.argv[sys.argv.index("--variant") + 1].split(",") if "--variant" in sys.argv else ["lio", "lio_cv"]
    main(a[0], "--smoke" in sys.argv, vs, sys.argv[sys.argv.index("--ch28") + 1] if "--ch28" in sys.argv else None,
         sys.argv[sys.argv.index("--seq") + 1] if "--seq" in sys.argv else KEY)
