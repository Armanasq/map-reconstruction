"""Two-view geometry on unit bearings, used by labs/ch32/mvg.py and labs/ch33: matching, the eight-point essential
matrix, RANSAC, linear triangulation, decomposition of E, linear PnP with Gauss-Newton refinement, and the synthetic
known-answer check M1. numpy and scipy only, so the tests run without the dataset or pycolmap.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

THR = 2.0 / 698.0                                         # RANSAC threshold for E: 2 px at the image centre, in radians
THR_PNP = 12.0 / 698.0                                    # for PnP: 12 px, COLMAP's default (History in mvg.py, diag_m4.py)


def match(d1, d2, ratio=0.8):
    """Mutual nearest neighbours that also pass Lowe's ratio test. Returns index pairs (M, 2)."""
    t2 = cKDTree(d2); dist, j = t2.query(d1, k=2)
    ok = dist[:, 0] < ratio * dist[:, 1]
    back = cKDTree(d1).query(d2, k=1)[1]
    i = np.nonzero(ok & (back[j[:, 0]] == np.arange(len(d1))))[0]
    return np.c_[i, j[i, 0]]


# ---------------------------------------------------------------- two-view geometry
def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def essential_8pt(b1, b2):
    """E with b2^T E b1 = 0 from >= 8 bearing pairs, singular values forced to (1, 1, 0)."""
    A = np.einsum("ni,nj->nij", b2, b1).reshape(len(b1), 9)
    E = np.linalg.svd(A)[2][-1].reshape(3, 3)
    U, _, Vt = np.linalg.svd(E)
    return U @ np.diag([1.0, 1.0, 0.0]) @ Vt


def epi_err(E, b1, b2):
    """Angular distance (rad) of each ray from the epipolar plane of its partner, averaged over both images."""
    l2 = b1 @ E.T; l1 = b2 @ E
    e2 = np.abs(np.sum(b2 * l2, 1)) / (np.linalg.norm(l2, axis=1) + 1e-15)
    e1 = np.abs(np.sum(b1 * l1, 1)) / (np.linalg.norm(l1, axis=1) + 1e-15)
    return 0.5 * (np.arcsin(np.clip(e1, 0, 1)) + np.arcsin(np.clip(e2, 0, 1)))


def ransac_E(b1, b2, rng, thr=THR, iters=2000):
    """Eight-point RANSAC. Returns E refitted on the inliers, the inlier mask, and the draw of the first sample
    that was all inliers of the final model (for the 1/w^8 comparison)."""
    best, n = None, len(b1); first = None; draws = []
    for k in range(iters):
        s = rng.choice(n, 8, replace=False); E = essential_8pt(b1[s], b2[s]); inl = epi_err(E, b1, b2) < thr
        draws.append(s)
        if best is None or inl.sum() > best.sum():
            best = inl
    for k, s in enumerate(draws):
        if best[s].all():
            first = k + 1; break
    E = essential_8pt(b1[best], b2[best]); inl = epi_err(E, b1, b2) < thr
    return E, inl, first


def triangulate(T1, T2, b1, b2):
    """Linear (DLT) triangulation from bearings: each view gives b x (R X + t) = 0. T: cam_from_world (4x4)."""
    def sk(b):
        z = np.zeros(len(b)); return np.stack([np.stack([z, -b[:, 2], b[:, 1]], 1), np.stack([b[:, 2], z, -b[:, 0]], 1),
                                               np.stack([-b[:, 1], b[:, 0], z], 1)], 1)
    A = np.concatenate([sk(b1) @ T1[:3], sk(b2) @ T2[:3]], 1)          # (N, 6, 4)
    x = np.linalg.svd(A)[2][:, -1]
    return x[:, :3] / x[:, 3:]


def decompose_E(E, b1, b2):
    """The (R, t) of the four candidates that puts most triangulated points in front of both cameras.
    Convention: x2 = R x1 + t, |t| = 1."""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0: U = -U
    if np.linalg.det(Vt) < 0: Vt = -Vt
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]); best = None
    for R in (U @ W @ Vt, U @ W.T @ Vt):
        for t in (U[:, 2], -U[:, 2]):
            T2 = np.eye(4); T2[:3, :3] = R; T2[:3, 3] = t
            X = triangulate(np.eye(4), T2, b1, b2)
            front = ((np.sum(X * b1, 1) > 0) & (np.sum((X @ R.T + t) * b2, 1) > 0)).sum()
            if best is None or front > best[0]:
                best = (front, R, t)
    return best[1], best[2]


def pnp_dlt(X, b):
    """Linear PnP from >= 6 world points and bearings: b x (R X + t) = 0, then R projected onto SO(3)."""
    A = []
    for x, u in zip(X, b):
        S = skew(u); Xh = np.r_[x, 1.0]
        A.append(np.kron(S, Xh[None]))                    # 3 x 12 rows for P = [R | t] stacked by rows
    P = np.linalg.svd(np.vstack(A))[2][-1].reshape(3, 4)
    U, s, Vt = np.linalg.svd(P[:, :3]); R = U @ Vt; sc = s.mean()
    if np.linalg.det(R) < 0: R, sc = -R, -sc
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = P[:, 3] / sc
    return T


def ang_res(T, X, b):
    Y = X @ T[:3, :3].T + T[:3, 3]; Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    return np.arccos(np.clip(np.sum(Y * b, 1), -1, 1))


def pnp_refine(T, X, b, iters=20):
    """Gauss-Newton on the tangent-plane error of each bearing, left perturbation of cam_from_world."""
    for _ in range(iters):
        Y = X @ T[:3, :3].T + T[:3, 3]; r = np.linalg.norm(Y, axis=1); y = Y / r[:, None]
        Pm = np.eye(3)[None] - y[:, :, None] * y[:, None, :]          # projector onto the tangent plane of y
        e = np.einsum("nij,nj->ni", Pm, y - b)                          # residual (3 per point, rank 2)
        J = np.einsum("nij,njk->nik", Pm / r[:, None, None], np.concatenate([-np.stack([skew(v) for v in Y]), np.tile(np.eye(3), (len(Y), 1, 1))], 2))
        H = np.einsum("nki,nkj->ij", J, J); g = np.einsum("nki,nk->i", J, e)
        if np.linalg.cond(H) > 1e12:                         # too few or degenerate points: no step exists
            return None
        dx = -np.linalg.solve(H, g); dT = np.eye(4); dT[:3, :3] = Rotation.from_rotvec(dx[:3]).as_matrix(); dT[:3, 3] = dx[3:]
        T = dT @ T
        if np.linalg.norm(dx) < 1e-12:
            break
    return T


def ransac_pnp(X, b, rng, thr=THR_PNP, iters=500):
    best = None
    for _ in range(iters):
        s = rng.choice(len(X), 6, replace=False); T = pnp_dlt(X[s], b[s]); inl = ang_res(T, X, b) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best.sum() < 6:                                       # no sample explained six points: PnP failed
        return None, best
    T = pnp_refine(pnp_dlt(X[best], b[best]), X[best], b[best])
    if T is None:
        return None, best
    inl = ang_res(T, X, b) < thr
    if inl.sum() < 6:                                        # the refitted pose explains fewer than six: failed
        return None, inl
    return pnp_refine(T, X[inl], b[inl]), inl


def rot_err(Ra, Rb):
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(Ra.T @ Rb).as_rotvec())))


def dir_err(ta, tb):
    c = ta @ tb / (np.linalg.norm(ta) * np.linalg.norm(tb)); return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def synthetic(rng):
    X = rng.uniform([-5, -3, 4], [5, 3, 15], (200, 3))
    R = Rotation.from_rotvec([0.05, -0.2, 0.03]).as_matrix(); t = np.array([0.6, 0.05, 0.1])
    b1 = X / np.linalg.norm(X, axis=1, keepdims=True); Y = X @ R.T + t; b2 = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    bad = rng.choice(200, 60, replace=False); b2o = b2.copy(); b2o[bad] = rng.normal(size=(60, 3)); b2o[bad] /= np.linalg.norm(b2o[bad], axis=1, keepdims=True)
    E, inl, _ = ransac_E(b1, b2o, rng, thr=1e-6, iters=500); Re, te = decompose_E(E, b1[inl], b2o[inl])
    T2 = np.eye(4); T2[:3, :3] = R; T2[:3, 3] = t; Xt = triangulate(np.eye(4), T2, b1, b2)
    Tp, _ = ransac_pnp(X, b2o, rng, thr=1e-6, iters=200)
    r = dict(E_rot_deg=rot_err(Re, R), E_dir_deg=dir_err(te, t), inliers=int(inl.sum()), tri_max_m=float(np.abs(Xt - X).max()),
             pnp_pos_m=float(np.linalg.norm(Tp[:3, 3] - t)), pnp_rot_deg=rot_err(Tp[:3, :3], R))
    r["PASS"] = bool(r["E_rot_deg"] < 1e-6 and r["E_dir_deg"] < 1e-6 and r["tri_max_m"] < 1e-9 and r["pnp_pos_m"] < 1e-6 and r["pnp_rot_deg"] < 1e-6)
    return r
