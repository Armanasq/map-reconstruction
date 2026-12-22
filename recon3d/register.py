"""Rigid registration of two point clouds. Written step by step in Chapter 27; Chapters 28 to 31 build on it.

Every pose here is T_target_source: it takes source coordinates to target coordinates, p_target = R p_source + t.
Clouds are (n, 3) arrays in metres. Angles are radians.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


@dataclass
class Fit:
    """A registration and the evidence needed to judge it. A pose without the evidence is not a result."""
    T: np.ndarray               # 4 x 4, target from source
    rms: float                  # m, root mean square of the residuals that were minimised
    overlap: float              # share of the source points that found a partner, 0 to 1
    weakest: float              # smallest eigenvalue of the translation information per pair, 0 (free to slide) to 1/3
    direction: np.ndarray       # unit vector in the target frame along which the pose is least certain
    iterations: int
    converged: bool             # the last step was below the tolerance


def transform(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def kabsch(P, Q):
    """The rigid motion that takes the rows of P to the matching rows of Q with least squared distance (Section 27.1)."""
    if P.shape != Q.shape or len(P) < 3:
        raise ValueError(f"need at least three matched points, got {P.shape} and {Q.shape}")
    p, q = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - p).T @ (Q - q))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    T = np.eye(4); T[:3, :3] = Vt.T @ D @ U.T; T[:3, 3] = q - T[:3, :3] @ p
    return T


def normals(Q, k=20):
    """A unit normal for each point of Q from its k nearest neighbours; the sign is arbitrary (Section 27.2)."""
    _, idx = cKDTree(Q).query(Q, k)
    X = Q[idx] - Q[idx].mean(1, keepdims=True)
    return np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))[1][:, :, 0]


def exp(x):
    """The 4 x 4 motion of a small step x = (rotation vector, translation)."""
    T = np.eye(4); T[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix(); T[:3, 3] = x[3:]
    return T


def plane_system(S, Q, N):
    """Residuals r (n,) and Jacobian A (n, 6) of the point-to-plane cost for a step applied on the left of the pose."""
    return np.einsum("ij,ij->i", S - Q, N), np.hstack([np.cross(S, N), N])


def icp(source, target, guess=None, max_distance=1.0, iterations=60, tolerance=1e-6, target_normals=None):
    """Point-to-plane ICP. Returns a Fit; raises ValueError if fewer than six points find a partner. A target whose normals
    are all exactly equal fixes only three of the six motions and raises numpy's LinAlgError; real normals differ a
    little, the fit then returns, and `weakest` tells how free it was to slide."""
    T = np.eye(4) if guess is None else np.array(guess, float)
    N = normals(target) if target_normals is None else target_normals
    tree, converged = cKDTree(target), False
    for it in range(1, iterations + 1):
        S = transform(T, source)
        d, j = tree.query(S, distance_upper_bound=max_distance); ok = np.isfinite(d)
        if ok.sum() < 6:
            raise ValueError(f"only {ok.sum()} points have a partner within {max_distance} m: the guess is too far off")
        r, A = plane_system(S[ok], target[j[ok]], N[j[ok]])
        x = np.linalg.solve(A.T @ A, -A.T @ r)
        T = exp(x) @ T
        if np.linalg.norm(x[:3]) + np.linalg.norm(x[3:]) < tolerance:
            converged = True; break
    S = transform(T, source); d, j = tree.query(S, distance_upper_bound=max_distance); ok = np.isfinite(d)
    r, _ = plane_system(S[ok], target[j[ok]], N[j[ok]])
    w, V = np.linalg.eigh(N[j[ok]].T @ N[j[ok]] / ok.sum())
    return Fit(T, float(np.sqrt(np.mean(r ** 2))), float(ok.mean()), float(w[0]), V[:, 0], it, converged)


def difference(A, B):
    """How far pose B is from pose A: (metres, degrees)."""
    D = np.linalg.inv(A) @ B
    return float(np.linalg.norm(D[:3, 3])), float(np.degrees(np.linalg.norm(Rotation.from_matrix(D[:3, :3]).as_rotvec())))
