"""Do distant shared points explain the error of the rig's distances in the hands-on reconstruction of Chapter 33?

    python -W error -m labs.ch33.diag_rig_distance MODEL_DIR SCALE OUT_JSON

MODEL_DIR is a COLMAP model of the hands-on page (ten seconds, 21 frames), SCALE its scale from the alignment with the
reference. In the page's run the distance from cam0 to cam1 came out at 85.1 mm and to cam2 at 69.2 mm. The calibration
has 77.2 and 76.7 mm.

Everything from here to "Results" was written before the first run of this script.

Hypothesis. A point that cam0 and a side camera both see ties the two together. A distant one fixes their relative
rotation and says little about their distance. If most shared points are distant, the distance is badly determined, and
an error of 8 mm is what the noise of the features produces.

Method. For each side camera: take the points of the model that both cameras see, hold the poses of cam0, and estimate
one fixed transform cam0 -> cam c together with these points from their observations in the two cameras (bundle
adjustment, points eliminated first, Huber at 1 px). Its translation is the rig's distance. Its spread comes from a
bootstrap over the points (100 draws). Repeat with the nearer and with the further half of the points.

Checks
 K1 known answer: observations computed from the calibrated rig without noise give its distance back to 0.01 mm
 K2 all shared points give COLMAP's own distance to 3 mm for both cameras. Otherwise this small problem is not a model
    of what COLMAP did, and the test decides nothing
Rule, with err = |distance - calibration|
 supported: err <= 2 sd with all points for both cameras, and err of the nearer half <= half of err of the further half
            for both
 refuted:   err > 3 sd with all points for either camera, or err of the nearer half >= err of the further half for either
 anything else: undecided

History. The first run reached its time limit of ten minutes and printed nothing. The sums over the observations are
now made with a sparse matrix (`rig_blocks`) instead of `ba_blocks`; main compares the two before it uses the fast one.
The second run finished cam1 and
reached the limit in cam2. OUT_JSON is now written after each camera, and a camera found there is not computed again.
Method, checks and rule are unchanged.

Results (23 Dec, results/ch33/diag_rig_distance.json). Not decided: K1 passed, K2 failed for cam2, where this small
problem gives 73.3 mm and COLMAP 69.2. cam1, whose shared points lie at a median 43 m: 83.3 mm, sd 0.9, nearer half 80.2,
further half 129.3. cam2, points at 6 m: sd 0.3, nearer half 73.7, further half 73.0.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pycolmap
from scipy.sparse import csr_matrix

from recon3d import spires as SP
from recon3d.multiview import CAMS, ba_blocks, bearing_system, centre, unit
from recon3d.register import exp

PX = 1 / 698


def rig_blocks(T0, R, X, frame, side, pt, b, huber, P):
    """`ba_blocks` with all frames of the side camera summed into one block. P (points x observations) holds ones."""
    n = len(T0); r, Jc, Jp = bearing_system(np.concatenate([T0, R @ T0])[frame + n * side], X[pt], b)
    e = np.linalg.norm(r, axis=1); w = np.minimum(1, huber / np.maximum(e, 1e-300)); m = np.minimum(e, huber)
    Jt = np.swapaxes(Jp * w[:, None, None], 1, 2); s = side.astype(bool); Js = Jc * (w * s)[:, None, None]
    V = (P @ (Jt @ Jp).reshape(-1, 9)).reshape(-1, 3, 3); W = (P @ (np.swapaxes(Js, 1, 2) @ Jp).reshape(-1, 18)).reshape(-1, 6, 3)
    U = np.einsum("nki,nkj->ij", Js[s], Jc[s]); gc = np.einsum("nki,nk->i", Js[s], r[s]); gp = P @ (Jt @ r[:, :, None])[:, :, 0]
    return np.sum(m * (2 * e - m)), U, V, W, gc, gp


def fit_rig(T0, R, X, frame, side, pt, b, huber=PX, iterations=60):
    """Rig transform R (cam c from cam0) and points X; the poses T0 of cam0 are held."""
    lam = 1e-4; P = csr_matrix((np.ones(len(pt)), (pt, np.arange(len(pt)))), (len(X), len(pt)))

    def blocks(R, X):
        return rig_blocks(T0, R, X, frame, side, pt, b, huber, P)

    cost, U, V, W, gc, gp = blocks(R, X)
    for _ in range(iterations):
        Vi = np.linalg.inv(V + lam * V * np.eye(3) + 1e-15 * np.eye(3)); WVi = W @ Vi
        S = U + lam * U * np.eye(6) - np.einsum("pij,pkj->ik", WVi, W)
        d = np.linalg.solve(S, -gc + np.einsum("pij,pj->i", WVi, gp))
        dp = np.einsum("pij,pj->pi", Vi, -gp - np.einsum("pij,i->pj", W, d))
        Rn, Xn = exp(d) @ R, X + dp; new = blocks(Rn, Xn)
        if new[0] < cost:
            gain = (cost - new[0]) / max(cost, 1e-300); R, X = Rn, Xn; cost, U, V, W, gc, gp = new; lam /= 10
            if gain < 1e-9:
                break
        else:
            lam *= 10
            if lam > 1e8:
                break
    return R, X, cost


def main(model, scale, out):
    m = pycolmap.Reconstruction(model); scale = float(scale); pose, obs = {}, {}
    for im in m.images.values():
        if im.has_pose:
            k, c = int(im.name[:5]), int(im.name[7]); cf = im.cam_from_world; cf = cf() if callable(cf) else cf
            pose[k, c] = np.vstack([cf.matrix(), [0, 0, 0, 1]])
            q = [p for p in im.points2D if p.has_point3D()]
            rays = CAMS[c].unproject(np.array([p.xy for p in q]) - .5)               # COLMAP counts from the corner of the first pixel
            obs[k, c] = [(p.point3D_id, r) for p, r in zip(q, rays)]
    res = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    for c in (1, 2):
        if f"cam{c}" in res:
            continue
        cal = SP.T_CAM_LIDAR[c] @ np.linalg.inv(SP.T_CAM_LIDAR[0]); d_cal = 1e3 * np.linalg.norm(centre(cal))
        ks = sorted(k for k, cc in pose if cc == 0 and (k, c) in pose); T0 = np.array([pose[k, 0] for k in ks])
        own = [pose[k, c] @ np.linalg.inv(pose[k, 0]) for k in ks]
        d_colmap = 1e3 * scale * float(np.median([np.linalg.norm(centre(T)) for T in own]))
        ids = sorted({p for k in ks for p, _ in obs[k, 0]} & {p for k in ks for p, _ in obs[k, c]}); at = {p: i for i, p in enumerate(ids)}
        rows = [(f, s, at[p], *r) for f, k in enumerate(ks) for s, cc in ((0, 0), (1, c)) for p, r in obs[k, cc] if p in at]
        A = np.array(rows); frame, side, pt, b = A[:, 0].astype(int), A[:, 1].astype(int), A[:, 2].astype(int), A[:, 3:]
        X = np.array([m.points3D[p].xyz for p in ids]); near = scale * np.linalg.norm(X - np.array([centre(T) for T in T0]).mean(0), axis=1)
        side_d = lambda R: 1e3 * scale * float(np.linalg.norm(centre(R)))
        P = csr_matrix((np.ones(len(pt)), (pt, np.arange(len(pt)))), (len(X), len(pt))); n = len(T0)
        slow = ba_blocks(np.concatenate([T0, own[0] @ T0]), X, frame + n * side, pt, b, PX)
        slow = slow[0], slow[1][n:].sum(0), slow[2], slow[3][n:].sum(0), slow[4][n:].sum(0), slow[5]
        for f, g in zip(rig_blocks(T0, own[0], X, frame, side, pt, b, PX, P), slow):
            assert np.allclose(f, g, rtol=1e-9, atol=1e-9 * np.abs(g).max()), "the fast sums differ from ba_blocks"
        # K1: the calibrated rig in the model's unit, seen without noise, from a start that is off by 1 cm and 0.3 deg
        true = cal.copy(); true[:3, 3] /= scale; both = np.concatenate([T0, true @ T0])[frame + len(T0) * side]
        clean = unit(np.einsum("nij,nj->ni", both[:, :3, :3], X[pt]) + both[:, :3, 3])
        k1 = side_d(fit_rig(T0, exp(np.r_[.005, 0, 0, .01, 0, 0]) @ true, X, frame, side, pt, clean)[0]) - d_cal

        def subset(keep, times=100, seed=33):
            new = np.cumsum(keep) - 1; o = keep[pt]; R, Xf, cost = fit_rig(T0, own[len(own) // 2], X[keep], frame[o], side[o], new[pt[o]], b[o])
            rng = np.random.default_rng(seed); n = int(keep.sum()); order = np.argsort(new[pt[o]], kind="stable"); starts = np.searchsorted(new[pt[o]][order], np.arange(n + 1)); D = []
            for _ in range(times):
                draw = rng.integers(0, n, n); take = np.concatenate([order[starts[i]:starts[i + 1]] for i in draw])
                name = np.repeat(np.arange(n), [starts[i + 1] - starts[i] for i in draw])
                D.append(side_d(fit_rig(T0, R, Xf[draw], frame[o][take], side[o][take], name, b[o][take])[0]))
            return dict(points=n, median_range_m=float(np.median(near[keep])), distance_mm=side_d(R), error_mm=side_d(R) - d_cal, sd_mm=float(np.std(D, ddof=1)))

        half = near < np.median(near); every = subset(np.ones(len(ids), bool)); n_, f_ = subset(half), subset(~half)
        res[f"cam{c}"] = dict(calibrated_mm=d_cal, colmap_mm=d_colmap, K1_error_mm=k1, K1=bool(abs(k1) < .01), K2=bool(abs(every["distance_mm"] - d_colmap) < 3), all=every, nearer=n_, further=f_)
        print(f"cam{c}", json.dumps(res[f"cam{c}"], indent=1), flush=True); Path(out).write_text(json.dumps(res, indent=1))
    e = lambda r, k: abs(r[k]["error_mm"]); R_ = [res["cam1"], res["cam2"]]; valid = all(r["K1"] and r["K2"] for r in R_)
    yes = all(e(r, "all") <= 2 * r["all"]["sd_mm"] and e(r, "nearer") <= .5 * e(r, "further") for r in R_)
    no = any(e(r, "all") > 3 * r["all"]["sd_mm"] or e(r, "nearer") >= e(r, "further") for r in R_)
    res["verdict"] = "not decided: a check failed" if not valid else "supported" if yes else "refuted" if no else "undecided"
    print(res["verdict"]); Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
