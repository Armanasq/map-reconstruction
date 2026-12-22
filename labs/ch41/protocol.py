"""Chapter 41.1: one trajectory, several published ways of scoring it.

    python -W error -m labs.ch41.protocol OUT_DIR

Trajectories of Keble College 04 (all in the base frame, TUM): the dataset's VILENS-SLAM, and this course's KISS-ICP
and cv odometry (Chapter 28), LiDAR-inertial odometry (Chapter 29) and the same after loop closure (Chapter 30).
Variants of the absolute trajectory error, each a choice found in published evaluations:
 A  reference interpolated at the estimate's times, rigid (SE(3)) Umeyama alignment, RMSE: this course's score
 B  as A with a similarity (Sim(3)) alignment, scale free, as for monocular methods
 C  nearest-timestamp association within 0.01 s instead of interpolation, then as A
 D  estimate interpolated at the reference's times instead, then as A
 E  no least-squares alignment: the first common pose of the estimate is placed on the reference's
 F  as A, median instead of RMSE
 G  as A, but the LiDAR frame's poses scored instead of the base frame's (both trajectories moved by T_base_lidar,
    the estimate on the wrong side: a frame-convention mistake)
Checks, written before running:
 P1 (published value) A on VILENS-SLAM equals Table 3 of Tao et al. (2025), 0.16 m, within 0.01 m
 P2 (known answer, hand calculation) the reference itself, scaled by 1.01 about its centroid, rotated by 30 deg about
    z and shifted by (5, -3, 1) m: B gives 0 (at most 1e-9 m) and A gives 0.01 x the RMS distance of the reference's
    positions from their centroid (within 1e-6 relative)
 P3 (accounting) every variant scores the same estimate poses that have reference coverage, except C, which reports
    how many it kept
Predictions (not checks): the ranking of the five trajectories is the same under A, B, C, D and F; E is larger than A
for every trajectory, by more than a factor of 2 for the three LiDAR-only ones.
Notes, 22 Dec 2026. P3's text excepts only C, the code also leaves out D: D scores the reference's times, so its count (14,708
for VILENS-SLAM) cannot equal the estimate's. And D leaves out 66 reference times at which VILENS-SLAM has a pose exactly,
because spires.interp gives NaN there after a gap (keep_exact); with them D is 0.1558 m over 14,774 times, not 0.1557 m.
"""
import json, sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from labs.ch28 import odom as O
from recon3d import spires as SP

ROOT = Path(__file__).resolve().parents[2]
TRAJ = {"VILENS-SLAM": None, "KISS-ICP": "results/ch28/full/kiss-tum.txt", "cv odometry": "results/ch28/full/cv-tum.txt",
        "LiDAR-inertial": "results/ch29/full/lio-tum.txt", "LiDAR-inertial + loops": "results/ch30/full/lio/gnc-tum.txt"}


def sim3(a, b):
    """Umeyama (1991) with scale: s, R, t minimising |a - (s R b + t)|^2."""
    ma, mb = a.mean(0), b.mean(0); A, B = a - ma, b - mb; U, S, Vt = np.linalg.svd(A.T @ B / len(a))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (B ** 2).sum(1).mean()
    return s, R, ma - s * R @ mb


def rmse(e):
    return float(np.sqrt((e ** 2).sum(1).mean()))


def variants(ref, te, Te):
    out = {}; G = SP.interp(ref[0], ref[1], te); ok = np.isfinite(G[:, 0, 0]); g, x = G[ok, :3, 3], Te[ok, :3, 3]; n = int(ok.sum())
    R, t = O.umeyama(g, x); e = g - (x @ R.T + t); out["A"] = dict(ate_m=rmse(e), poses=n)
    s, R2, t2 = sim3(g, x); out["B"] = dict(ate_m=rmse(g - (s * x @ R2.T + t2)), poses=n, scale=float(s))
    j = np.searchsorted(ref[0], te); j = np.clip(j, 1, len(ref[0]) - 1); j = np.where(np.abs(ref[0][j - 1] - te) < np.abs(ref[0][j] - te), j - 1, j)
    m = np.abs(ref[0][j] - te) <= 0.01; gc, xc = ref[1][j[m], :3, 3], Te[m, :3, 3]; R, t = O.umeyama(gc, xc)
    out["C"] = dict(ate_m=rmse(gc - (xc @ R.T + t)), poses=int(m.sum()))
    X = SP.interp(te, Te, ref[0], max_gap=1.0); k = np.isfinite(X[:, 0, 0]); R, t = O.umeyama(ref[1][k, :3, 3], X[k, :3, 3])
    out["D"] = dict(ate_m=rmse(ref[1][k, :3, 3] - (X[k, :3, 3] @ R.T + t)), poses=int(k.sum()))
    i0 = int(np.nonzero(ok)[0][0]); A0 = G[i0] @ np.linalg.inv(Te[i0]); y = Te[ok] @ np.eye(4); y = np.einsum("ij,njk->nik", A0, y)[:, :3, 3]
    out["E"] = dict(ate_m=rmse(g - y), poses=n)
    out["F"] = dict(ate_m=float(np.median(np.linalg.norm(e, axis=1))), poses=n)
    GL = G[ok] @ SP.T_BASE_LIDAR; XL = SP.T_BASE_LIDAR @ Te[ok]
    R, t = O.umeyama(GL[:, :3, 3], XL[:, :3, 3]); out["G"] = dict(ate_m=rmse(GL[:, :3, 3] - (XL[:, :3, 3] @ R.T + t)), poses=n)
    return out


def check_p2(ref):
    g = ref[1][:, :3, 3]; c = g.mean(0); Rz = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    x = (1.01 * (g - c)) @ Rz.T + c + np.array([5.0, -3.0, 1.0])
    s, R, t = sim3(g, x); b = rmse(g - (s * x @ R.T + t)); R1, t1 = O.umeyama(g, x); a = rmse(g - (x @ R1.T + t1))
    expect = 0.01 * float(np.sqrt(((g - c) ** 2).sum(1).mean()))
    return dict(B_m=b, A_m=a, A_expected_m=expect, PASS=bool(b <= 1e-9 and abs(a - expect) <= 1e-6 * expect))


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ref = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); res = dict(P2=check_p2(ref), trajectories={})
    for name, f in TRAJ.items():
        te, Te = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/vilens-slam-tum.txt" if f is None else ROOT / f)
        res["trajectories"][name] = variants(ref, te, Te); print(name, {k: round(v["ate_m"], 3) for k, v in res["trajectories"][name].items()}, flush=True)
    a = res["trajectories"]["VILENS-SLAM"]["A"]["ate_m"]; res["P1"] = dict(ate_m=a, published_m=0.16, PASS=bool(abs(a - 0.16) <= 0.01))
    n = {k: v["A"]["poses"] for k, v in res["trajectories"].items()}
    res["P3"] = dict(PASS=bool(all(v[x]["poses"] == v["A"]["poses"] for v in res["trajectories"].values() for x in "BEFG")), poses=n)
    rank = {x: sorted(res["trajectories"], key=lambda k: res["trajectories"][k][x]["ate_m"]) for x in "ABCDEFG"}; res["rankings"] = rank
    res["PASS"] = bool(res["P1"]["PASS"] and res["P2"]["PASS"] and res["P3"]["PASS"])
    print("P1", res["P1"], "\nP2", res["P2"], "\nP3", res["P3"]["PASS"]); [print(x, r) for x, r in rank.items()]
    (out / "protocol.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
