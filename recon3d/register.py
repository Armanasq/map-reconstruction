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
    weakest: float              # smallest eigenvalue of the translation block alone, 0 to 1/3. Blind to turns: judge with `least`
    direction: np.ndarray       # unit vector in the target frame that belongs to `weakest`
    iterations: int
    converged: bool             # the last step was below the tolerance
    least: float = np.nan       # smallest eigenvalue of the whole problem per pair, 0: some motion is free (Section 27.3)
    motion: np.ndarray = None   # that motion, (turn, shift), target frame: shift in m, turn as the shift of a point `arm` away
    arm: float = np.nan         # m, root mean square distance of the matched points from their centre
    centre: np.ndarray = None   # that centre, the point the turn in `motion` is about, target frame
    information: np.ndarray = None      # (6, 6) A^T A of the step (turn, shift) applied on the left; m^2, m and 1
    step: float = np.nan        # length of the last step, rad + m: how far from converged a fit is that is not


def transform(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def kabsch(P, Q, any_turn=False):
    """The rigid motion that takes the rows of P to the matching rows of Q with least squared distance (Section 27.1).
    Points on one line leave the turn about that line undecided, and are refused. any_turn=True accepts them and returns one
    of the equally good motions: right where only the distances left over are used, as in an error after alignment."""
    if P.shape != Q.shape or len(P) < 3:
        raise ValueError(f"need at least three matched points, got {P.shape} and {Q.shape}")
    p, q = P.mean(0), Q.mean(0)
    U, s, Vt = np.linalg.svd((P - p).T @ (Q - q))
    if not any_turn and s[1] <= 1e-6 * s[0]:                                # both sets must spread in a second direction
        raise ValueError("the matched points lie on one line: the turn about that line is undecided")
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


def scaled_rows(S, N):
    """The rows (n, 6) with every unknown in metres, their centre and arm: a turn is taken about the centre of the points and
    counted as the shift it gives a point at the distance `arm`, their root mean square distance from it (Section 27.3)."""
    centre = S.mean(0); arm = np.sqrt(((S - centre) ** 2).sum(1).mean())
    return np.hstack([np.cross(S - centre, N) / arm, N]), centre, arm


def observability(S, N):
    """Eigenvalues (6,), small to large, of the scaled information per pair, the motions that belong to them in columns,
    centre and arm. A push of 1 cm along a motion with eigenvalue e raises the mean squared residual by e cm^2."""
    B, centre, arm = scaled_rows(S, N); size, motions = np.linalg.eigh(B.T @ B / len(B))
    return size, motions, centre, arm


def observable_step(r, S, N, limit):
    """The step x = (turn, shift) that lowers the residuals r, taken only along motions whose eigenvalue is above `limit`. The
    others keep what the guess said (Zhang et al. 2016)."""
    B, centre, arm = scaled_rows(S, N); size, motions = np.linalg.eigh(B.T @ B / len(B)); V = motions[:, size > limit]
    y = -V @ (V.T @ (B.T @ r / len(B)) / size[size > limit])
    turn = y[:3] / arm
    return np.r_[turn, y[3:] - np.cross(turn, centre)]                     # from a turn about the centre to one about the origin


def covariance(fit):
    """(6, 6) covariance of the pose for a small step on its right, T exp(x), x = (turn, shift) in the source's frame, if every
    pair were right and its residual independent of the others. Real pairs are neither: multiply it (Chapter 27, build page)."""
    R, t = fit.T[:3, :3], fit.T[:3, 3]; A = np.zeros((6, 6)); A[:3, :3] = A[3:, 3:] = R
    A[3:, :3] = np.cross(t, R, axisb=0).T                                   # a step x on the right is the step A x on the left
    return fit.rms ** 2 * np.linalg.inv(A.T @ fit.information @ A)


def icp(source, target, guess=None, max_distance=1.0, iterations=60, tolerance=1e-6, target_normals=None, observable=None):
    """Point-to-plane ICP. Returns a Fit; raises ValueError if fewer than six points find a partner. A target whose normals
    are all exactly equal fixes only three of the six motions and raises numpy's LinAlgError; real normals differ a
    little, the fit then returns, and `least` tells how free some motion was. With `observable` set to a limit, motions whose
    eigenvalue is below it are not touched and stay as the guess has them."""
    T = np.eye(4) if guess is None else np.array(guess, float)
    N = normals(target) if target_normals is None else target_normals
    tree, converged = cKDTree(target), False
    for it in range(1, iterations + 1):
        S = transform(T, source)
        d, j = tree.query(S, distance_upper_bound=max_distance); ok = np.isfinite(d)
        if ok.sum() < 6:
            raise ValueError(f"only {ok.sum()} points have a partner within {max_distance} m: the guess is too far off")
        r, A = plane_system(S[ok], target[j[ok]], N[j[ok]])
        x = np.linalg.solve(A.T @ A, -A.T @ r) if observable is None else observable_step(r, S[ok], N[j[ok]], observable)
        T = exp(x) @ T
        step = np.linalg.norm(x[:3]) + np.linalg.norm(x[3:])
        if step < tolerance:
            converged = True; break
    S = transform(T, source); d, j = tree.query(S, distance_upper_bound=max_distance); ok = np.isfinite(d)
    r, A = plane_system(S[ok], target[j[ok]], N[j[ok]])
    w, V = np.linalg.eigh(N[j[ok]].T @ N[j[ok]] / ok.sum()); size, motions, centre, arm = observability(S[ok], N[j[ok]])
    return Fit(T, float(np.sqrt(np.mean(r ** 2))), float(ok.mean()), float(w[0]), V[:, 0], it, converged,
               float(size[0]), motions[:, 0], float(arm), centre, A.T @ A, float(step))


def difference(A, B):
    """How far pose B is from pose A: (metres, degrees)."""
    D = np.linalg.inv(A) @ B
    return float(np.linalg.norm(D[:3, 3])), float(np.degrees(np.linalg.norm(Rotation.from_matrix(D[:3, :3]).as_rotvec())))
