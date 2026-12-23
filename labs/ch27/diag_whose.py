"""Chapter 27: whose error does the triangle show, and whose does it hide?

    python -W error -m labs.ch27.diag_whose OUT_JSON [--triples 40]

A triangle T_02^-1 T_12 T_01 closes exactly if every sweep k carries one rigid error E_k of its own: T_ij = E_j T*_ij E_i^-1
cancels round the loop, whatever the E_k are. Imperfect de-skewing leaves such an error in a cloud. So the triangle of
diag_k2b.py cannot see it, and the comparison with the reference can. Two tests that see it:

1. Two de-skews. Each sweep is de-skewed twice: A with the reference trajectory, C with the gyroscope's turn within the
   sweep and one mean velocity over the second around it. The rigid part of the difference between A and C is E for this pair of de-skews
   (kabsch on the same returns). A triangle in which each sweep enters its two registrations with different de-skews does
   not cancel E.
2. A third witness. The gyroscope measures the turn between two sweeps without LiDAR and without the reference. Bias, a
   3 x 3 matrix (scale and mounting) and a time offset, 13 numbers, are fitted once to the reference over the whole walk. If
   the errors of reference, gyroscope and registration are independent, their three differences give three variances:
   var(ref) = (|ref-gyro|^2 + |ref-reg|^2 - |reg-gyro|^2) / 2, and so on. Not quite independent here: clouds A were
   de-skewed with the reference and clouds C with the gyroscope, so both are reported. Nor is the gyroscope
   independent of the reference: it was fitted to it, and the program that made the reference may have read it. An error they
   share is charged to the registration. Negative variances (printed with a minus sign) show that the assumption fails.

Both for sweeps 1 and 10 apart, with the lab's normals (Open3D, up to 20 neighbours within 1 m) and the 20 nearest, 40
triples over the walk, recon3d.register.icp from the reference start. The covariance test divides each loop's error
by the standard deviation that sigma^2 (A^T A)^-1 of its three registrations predicts for it.
No prediction was written before the first run. Sanity check with a known answer: the fitted mounting of the gyroscope
should differ from the calibration by about the 0.91 deg that Chapter 8 (check X1) found.
"""
import json, sys, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from recon3d import spires as SP
from recon3d.cloud import thin
from recon3d.deskew import integrate, returns
from recon3d.register import difference, icp, kabsch, normals, transform

M = SP.T_BASE_LIDAR; R_LI = Rotation.from_matrix((np.linalg.inv(M) @ SP.T_BASE_IMU)[:3, :3]); _G = {}


def _init():
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); t, _, w = SP.imu("kb04")
    _G.update(sw=SP.Sweeps("kb04"), ts=ts, T=T, turned=integrate(t, w))


def lab_normals(Q):
    c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Q)); c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=20))
    return np.asarray(c.normals)


def gyro_turn(a, b):
    """Rotation that takes LiDAR coordinates at time a to those at time b, from the gyroscope alone."""
    return R_LI * (_G["turned"](b).inv() * _G["turned"](a)) * R_LI.inv()


def two_deskews(k):
    ts, T = _G["ts"], _G["T"]; p, t, _ = returns(_G["sw"][k]); X = SP.interp(ts, T, t) @ M; m = np.median(t)
    G, before, after = SP.interp(ts, T, [m, m - 0.5, m + 0.5]) @ M
    if not (np.isfinite(X).all() and np.isfinite(before + after).all()):
        return None
    A = (np.einsum("nij,nj->ni", X[:, :3, :3], p) + X[:, :3, 3] - G[:3, 3]) @ G[:3, :3]
    C = gyro_turn(t, m).apply(p) + (t - m)[:, None] * (G[:3, :3].T @ (after[:3, 3] - before[:3, 3]))
    return dict(A=thin(A), C=thin(C), G=G, t=m, E=kabsch(A, C))


def triple(i):
    s = {k: two_deskews(i + k) for k in (0, 1, 2, 10, 20)}
    if any(v is None for v in s.values()):
        return None
    out = dict(i=i, t={k: v["t"] for k, v in s.items()}, G={k: v["G"] for k, v in s.items()}, E=[difference(np.eye(4), v["E"]) for v in s.values()], fits={})
    N = {(k, w, r): f(s[k][w]) for k in (1, 2, 10, 20) for w in "AC" for r, f in (("k20", normals), ("lab", lab_normals))}
    for gap in (1, 10):
        for a, b in ((0, 1), (1, 2), (0, 2)):
            for wa, wb in ("AA", "CC", "CA", "AC") if (a, b) == (0, 2) else ("AA", "CC"):
                for r in ("k20", "lab"):
                    x, y = s[a * gap], s[b * gap]; f = icp(x[wa], y[wb], np.linalg.inv(y["G"]) @ x["G"], iterations=100, target_normals=N[b * gap, wb, r])
                    out["fits"][gap, a, b, wa + wb, r] = (f.T, f.information, f.rms)
    return out


def calibrate():
    """The gyroscope's 13 numbers, fitted to the reference over pairs of times 1 s apart; gross outliers are dropped."""
    ts, T = _G["ts"], _G["T"]; a = np.arange(ts[0] + 16, ts[-1] - 2, 0.37); A, B = SP.interp(ts, T, a) @ M, SP.interp(ts, T, a + 1) @ M
    ok = np.isfinite(A[:, 0, 0] + B[:, 0, 0]); a = a[ok]; ref = Rotation.from_matrix((np.linalg.inv(B[ok]) @ A[ok])[:, :3, :3])
    X = design(a, a + 1); y = (ref * gyro_turn(a, a + 1).inv()).as_rotvec().ravel(); keep = np.ones(len(y), bool)
    for _ in range(6):
        p = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]; r = np.abs(y - X @ p); keep = r < 4 * 1.4826 * np.median(r)
    return p, len(a)


def design(a, b):
    rate = lambda x: R_LI.apply((_G["turned"](x - 0.05).inv() * _G["turned"](x + 0.05)).as_rotvec() / 0.1)
    turn, change = gyro_turn(a, b).as_rotvec(), rate(b) - rate(a); X = np.zeros((3 * len(a), 13))
    for k in range(3):
        X[k::3, k] = b - a; X[k::3, 3 + 3 * k:6 + 3 * k] = turn; X[k::3, 12] = change[:, k]
    return X


def left_adjoint(T):
    A = np.zeros((6, 6)); A[:3, :3] = A[3:, 3:] = T[:3, :3]; A[3:, :3] = np.cross(T[:3, 3], T[:3, :3], axisb=0).T
    return A


def summary(rows, p):
    med = lambda v: np.median(v, axis=0).tolist(); robust = lambda v: 1.4826 * np.median(np.abs(v), axis=0); res = {}
    E = np.array([e for r in rows for e in r["E"]]); res["rigid_difference_of_the_two_deskews_median_m_deg"] = med(E)
    for rule in ("lab", "k20"):
        for gap in (1, 10):
            f = lambda r, a, b, w: r["fits"][gap, a, b, w, rule]; loops, z = {}, {}
            for name, (x, y, w) in dict(same_clouds_A=("AA", "AA", "AA"), same_clouds_C=("CC", "CC", "CC"), mixed_1=("AA", "CC", "CA"), mixed_2=("CC", "AA", "AC")).items():
                L, q = [], []
                for r in rows:
                    f01, f12, f02 = f(r, 0, 1, x), f(r, 1, 2, y), f(r, 0, 2, w); L.append(difference(f02[0], f12[0] @ f01[0]))
                    D = f12[0] @ f01[0] @ np.linalg.inv(f02[0]); e = np.r_[Rotation.from_matrix(D[:3, :3]).as_rotvec(), D[:3, 3]]; C = lambda g: g[2] ** 2 * np.linalg.inv(g[1]); Ad = left_adjoint(f12[0])
                    q.append(e / np.sqrt(np.diag(C(f12) + Ad @ C(f01) @ Ad.T + C(f02))))
                loops[name], z[name] = med(L), robust(np.array(q)).round(2).tolist()
            D = {}
            for r in rows:
                for a, b in ((0, 1), (1, 2)):
                    ta, tb = np.array([r["t"][a * gap]]), np.array([r["t"][b * gap]]); gyro = Rotation.from_rotvec(design(ta, tb) @ p) * gyro_turn(ta, tb)[0]
                    Z = dict(reference=Rotation.from_matrix((np.linalg.inv(r["G"][b * gap]) @ r["G"][a * gap])[:3, :3]), gyroscope=gyro, **{w: Rotation.from_matrix(f(r, a, b, w * 2)[0][:3, :3]) for w in "AC"})
                    for u, v in (("reference", "gyroscope"), ("A", "reference"), ("A", "gyroscope"), ("C", "reference"), ("C", "gyroscope")):
                        D.setdefault(f"{u}-{v}", []).append(np.degrees((Z[u] * Z[v].inv()).as_rotvec()))
            D = {k: np.array(v) for k, v in D.items()}; var = {k: float(np.mean(robust(v - np.median(v, axis=0)) ** 2)) for k, v in D.items()}; share = {}
            for w in "AC":
                rg, ar, ag = var["reference-gyroscope"], var[f"{w}-reference"], var[f"{w}-gyroscope"]; root = lambda v: float(np.sign(v) * np.sqrt(abs(v)))
                share[w] = dict(reference=root((rg + ar - ag) / 2), gyroscope=root((rg + ag - ar) / 2), registration=root((ar + ag - rg) / 2))
            res[f"{rule}, {gap} apart"] = dict(loop_median_m_deg=loops, loop_over_predicted_sd=z, difference_median_deg={k: float(np.median(np.linalg.norm(v, axis=1))) for k, v in D.items()}, sd_per_axis_deg=share)
    return res


if __name__ == "__main__":
    n = int(sys.argv[sys.argv.index("--triples") + 1]) if "--triples" in sys.argv else 40; _init()
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2")), initializer=_init) as pool:
        rows = [r for r in pool.map(triple, [int(x) for x in np.linspace(200, len(_G["sw"]) - 300, 40)][:n]) if r is not None]
    p, times = calibrate(); W = p[3:12].reshape(3, 3); mounting = np.degrees(np.linalg.norm([W[2, 1] - W[1, 2], W[0, 2] - W[2, 0], W[1, 0] - W[0, 1]]) / 2)
    res = dict(triples=len(rows), gyroscope=dict(times=times, bias_deg_s=np.degrees(p[:3]).tolist(), mounting_error_deg=float(mounting), time_offset_ms=float(p[12] * 1e3)), **summary(rows, p))
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True); Path(sys.argv[1]).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
