"""Pose graphs: poses tied together by measured relative motions, solved at once. Written step by step in Chapter 30.

A pose X[i] is T_world_sensor. An edge says where pose j was seen from pose i: Z is T_i_j. Steps are applied on the right of a
pose, X exp(xi), with xi = (rho, phi), translation (m) first and rotation (rad) second, the order of recon3d.se3 (Chapter 4).
Sigmas follow the same order: (m, m, m, rad, rad, rad). gtsam puts the rotation first.
"""
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation

from recon3d.se3 import inv


# ---------------------------------------------------------------- one measurement (Section 30.2)
@dataclass
class Edge:
    """One measured relative motion between poses i and j."""
    i: int
    j: int
    Z: np.ndarray               # 4 x 4, T_i_j
    sigma: np.ndarray           # (6,), standard deviations of the error Log(Z^-1 X_i^-1 X_j)
    loop: bool = False          # only loops may be switched off by solve_robust


# The functions below take one pose (4, 4) or a stack (n, 4, 4) of them; `...` in an index stands for the stack, if there is one.
def cross_matrix(v):
    x, y, z = np.moveaxis(np.asarray(v, float), -1, 0); o = np.zeros_like(x)
    return np.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(np.shape(v)[:-1] + (3, 3))


def exp(xi):
    """exp_se3 of recon3d.se3 for one step or a stack of steps (..., 6)."""
    xi = np.asarray(xi, float); rho, phi = xi[..., :3], xi[..., 3:]; a = np.linalg.norm(phi, axis=-1, keepdims=True)
    small = a < 1e-3; s = np.where(small, 1, a)
    B = np.where(small, 1 / 2 - a ** 2 / 24, (1 - np.cos(s)) / s ** 2); C = np.where(small, 1 / 6 - a ** 2 / 120, (s - np.sin(s)) / s ** 3)
    T = np.zeros(xi.shape[:-1] + (4, 4)); T[..., 3, 3] = 1; T[..., :3, :3] = Rotation.from_rotvec(phi).as_matrix()
    T[..., :3, 3] = rho + B * np.cross(phi, rho) + C * np.cross(phi, np.cross(phi, rho))
    return T


def log(T):
    """log_se3 of recon3d.se3 for one pose or a stack: (..., 6), translation part first."""
    t = T[..., :3, 3]; phi = Rotation.from_matrix(T[..., :3, :3]).as_rotvec(); a = np.linalg.norm(phi, axis=-1, keepdims=True)
    small = a < 1e-3; s = np.where(small, 1, a)
    c = np.where(small, 1 / 12 + a ** 2 / 720, 1 / s ** 2 - np.cos(s / 2) / (2 * s * np.sin(s / 2)))
    return np.concatenate([t - np.cross(phi, t) / 2 + c * np.cross(phi, np.cross(phi, t)), phi], -1)


def adjoint(T):
    """The 6 x 6 matrix that moves a small step through T: T exp(xi) = exp(adjoint(T) xi) T."""
    R, t = T[..., :3, :3], T[..., :3, 3]; A = np.zeros(T.shape[:-2] + (6, 6))
    A[..., :3, :3] = A[..., 3:, 3:] = R; A[..., :3, 3:] = cross_matrix(t) @ R
    return A


def right_jacobian_inverse(e):
    """How log(E exp(xi)) grows with a small xi, at log(E) = e. First terms of a series; good to 1e-8 below half a radian."""
    a = np.zeros(e.shape[:-1] + (6, 6)); a[..., :3, :3] = a[..., 3:, 3:] = cross_matrix(e[..., 3:]); a[..., :3, 3:] = cross_matrix(e[..., :3])
    a2 = a @ a; a4 = a2 @ a2
    return np.eye(6) + a / 2 + a2 / 12 - a4 / 720 + a4 @ a2 / 30240


def linearize(Z, sigma, X_i, X_j):
    """Whitened residual r (..., 6) of a measured motion Z and its derivatives J_i, J_j (..., 6, 6) for right steps of the two poses."""
    invert = np.linalg.inv
    e = log(invert(Z) @ invert(X_i) @ X_j)
    J_j = right_jacobian_inverse(e)
    J_i = -J_j @ adjoint(invert(X_j) @ X_i)
    return e / sigma, J_i / sigma[..., None], J_j / sigma[..., None]


# ---------------------------------------------------------------- all of them (Section 30.2)
def stack(edges):
    """The edges as arrays: end points (m, 2), motions (m, 4, 4), sigmas (m, 6)."""
    ends = np.array([(e.i, e.j) for e in edges], int).reshape(-1, 2)
    return ends, np.array([e.Z for e in edges]).reshape(-1, 4, 4), np.array([e.sigma for e in edges], float).reshape(-1, 6)


def normal_equations(edges, X, weights=None):
    """H (6n, 6n) sparse, g (6n,) and the cost sum w r^T r. H is singular: relative motions do not say where the graph is."""
    ends, Z, sigma = stack(edges); w = np.ones(len(ends)) if weights is None else np.asarray(weights, float); n = 6 * len(X)
    r, J_i, J_j = linearize(Z, sigma, X[ends[:, 0]], X[ends[:, 1]]); J = np.concatenate([J_i, J_j], axis=2)       # (m, 6, 12)
    place = (6 * ends[:, :, None] + np.arange(6)).reshape(-1, 12)              # the 12 unknowns each edge touches
    g = np.zeros(n); np.add.at(g, place, np.einsum("k,kra,kr->ka", w, J, r))
    blocks = np.einsum("k,kra,krb->kab", w, J, J)
    row, col = np.repeat(place, 12, axis=1), np.tile(place, (1, 12))
    H = sp.csc_matrix((blocks.ravel(), (row.ravel(), col.ravel())), (n, n))    # entries at the same place are added
    return H, g, float(np.einsum("k,kr,kr->", w, r, r))


def squared_residuals(edges, X):
    """r^T r of every edge: about 6 for an edge whose sigma is honest, on average."""
    ends, Z, sigma = stack(edges); r = log(np.linalg.inv(Z) @ np.linalg.inv(X[ends[:, 0]]) @ X[ends[:, 1]]) / sigma
    return np.einsum("ki,ki->k", r, r)


@dataclass
class Solution:
    """Solved poses with the evidence needed to judge them."""
    X: np.ndarray               # (n, 4, 4)
    cost: float                 # sum of w r^T r at the solution
    freedom: int                # equations minus unknowns: what the cost should be about if the sigmas are honest
    iterations: int
    converged: bool             # the last step was below the tolerance
    weights: np.ndarray         # per edge, 1 used, 0 switched off
    factor: object = field(repr=False, default=None)
    free: np.ndarray = field(repr=False, default=None)

    def covariance(self, i, j=None):
        """Covariance of pose i, (6, 6), or of poses i and j together, (12, 12), for right steps and with the held pose exact."""
        want = np.concatenate([np.arange(6 * k, 6 * k + 6) for k in ([i] if j is None else [i, j])])
        place = np.full(6 * len(self.X), -1); place[self.free] = np.arange(len(self.free))
        C = np.zeros((len(want), len(want))); ok = place[want] >= 0
        rhs = np.zeros((len(self.free), ok.sum())); rhs[place[want][ok], np.arange(ok.sum())] = 1.0
        C[np.ix_(ok, ok)] = self.factor.solve(rhs)[place[want][ok]]
        return (C + C.T) / 2

    def relative_covariance(self, i, j):
        """Covariance of the pose of j seen from i, for a right step of T_i_j."""
        A = adjoint(inv(self.X[j]) @ self.X[i]); J = np.hstack([-A, np.eye(6)])
        return J @ self.covariance(i, j) @ J.T


def solve(edges, X, hold=0, weights=None, iterations=50, tolerance=1e-9):
    """The poses that agree best with the edges, starting at X, with pose `hold` kept where it is. Returns a Solution.

    Levenberg-Marquardt: the damping is zero as long as the plain Gauss-Newton step lowers the cost, and grows when it does not.
    Raises ValueError if an edge has a pose that does not exist or if some pose is not connected to the held one."""
    X = np.array(X, float); n = len(X); weights = np.ones(len(edges)) if weights is None else np.asarray(weights, float)
    check_graph(edges, weights, n, hold)
    free = np.delete(np.arange(6 * n), np.arange(6 * hold, 6 * hold + 6)); damping, converged = 0.0, False
    H, g, cost = normal_equations(edges, X, weights); it = 0
    while it < iterations and not converged:
        it += 1
        Hf = H[free][:, free]; D = sp.diags(Hf.diagonal())
        dx = np.zeros(6 * n); dx[free] = factorise(Hf + damping * D).solve(-g[free])
        trial = X @ exp(dx.reshape(n, 6))
        there = normal_equations(edges, trial, weights)
        if there[2] <= cost * (1 + 1e-12) + 1e-12:
            X, damping = trial, 0.0 if damping < 1e-6 else damping / 10
            converged = np.abs(dx).max() < tolerance
            H, g, cost = there
        else:
            damping = max(10 * damping, 1e-4)
            if damping > 1e8:
                break
    used = int((weights > 0).sum())
    return Solution(X, cost, 6 * used - 6 * (n - 1), it, bool(converged), weights.copy(), factorise(H[free][:, free]), free)


def factorise(H):
    """Sparse factors of a symmetric positive definite matrix, unknowns reordered to keep them sparse (Section 30.2)."""
    return splu(H.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))


def check_graph(edges, weights, n, hold):
    ends = np.array([(e.i, e.j) for e, w in zip(edges, weights) if w > 0], int).reshape(-1, 2)
    if len(weights) != len(edges) or not 0 <= hold < n or (len(ends) and (ends.min() < 0 or ends.max() >= n)):
        raise ValueError(f"edges, weights and the held pose must fit {n} poses")
    graph = sp.coo_matrix((np.ones(len(ends)), (ends[:, 0], ends[:, 1])), (n, n))
    pieces, label = connected_components(graph, directed=False)
    if pieces > 1:
        raise ValueError(f"{np.sum(label != label[hold])} of the {n} poses are not connected to pose {hold}")


# ---------------------------------------------------------------- loops that may be wrong (Section 30.3)
LIMIT = 16.8                    # r^T r beyond which a loop is not believed: 99 % of a chi-square with 6 degrees of freedom


def gnc_weight(r2, limit, mu):
    """Weight of a residual under the softened truncated cost: near mu = 0 the cost is convex, at large mu it is min(r2, limit)."""
    root = np.sqrt(limit * mu * (mu + 1) / np.maximum(r2, 1e-300)) - mu
    return np.where(r2 >= (mu + 1) / mu * limit, 0.0, np.where(r2 <= mu / (mu + 1) * limit, 1.0, np.clip(root, 0, 1)))


def solve_robust(edges, X, limit=LIMIT, growth=1.4):
    """solve() for graphs with wrong loops: graduated non-convexity with a truncated cost. Edges that are no loops are always kept.

    Returns the Solution, whose weights say which loops were used, and (weights, poses) of every round."""
    may_go = np.array([e.loop for e in edges], bool); w, history = np.ones(len(edges)), []
    r2 = squared_residuals(edges, X); worst = r2[may_go].max(initial=0.0)
    if 2 * worst <= limit:
        return solve(edges, X), history
    mu = limit / (2 * worst - limit)
    for _ in range(100):
        w[may_go] = gnc_weight(r2[may_go], limit, mu)
        X = solve(edges, X, weights=w, iterations=10, tolerance=1e-4).X
        r2 = squared_residuals(edges, X); history.append((w.copy(), X)); mu *= growth
        if np.array_equal(w[may_go], r2[may_go] <= limit):                     # every weight is 0 or 1 and fits its residual
            break
    w[may_go] = r2[may_go] <= limit
    return solve(edges, X, weights=w), history


# ---------------------------------------------------------------- from a walk to a graph and back
def keyframes(X, distance=1.0, angle=np.radians(15)):
    """Indices of poses that moved `distance` metres or turned `angle` radians since the last one kept."""
    keep = [0]
    for k in range(1, len(X)):
        D = inv(X[keep[-1]]) @ X[k]
        if np.linalg.norm(D[:3, 3]) >= distance or np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)) >= angle:
            keep.append(k)
    return np.array(keep)


def odometry_edges(X, sigma):
    """The chain: one edge between consecutive poses, holding the motion that X itself claims."""
    return [Edge(k, k + 1, inv(X[k]) @ X[k + 1], np.asarray(sigma, float)) for k in range(len(X) - 1)]


def carry(X, key, X_key):
    """All poses X after their keyframes `key` moved to X_key: each keeps its motion since the last keyframe before it."""
    last = np.searchsorted(key, np.arange(len(X)), "right") - 1
    return X_key[last] @ np.linalg.inv(X[key[last]]) @ X


# ---------------------------------------------------------------- places that look alike (Section 30.1)
def describe_place(P, rings=20, sectors=60, radius=40.0, floor=-3.0):
    """Scan Context: (rings, sectors) heights of the highest point above `floor` in each cell around the sensor. P (n, 3), z up."""
    r = np.hypot(P[:, 0], P[:, 1]); turn = np.arctan2(P[:, 1], P[:, 0]) % (2 * np.pi); near = r < radius
    ring = (r[near] / radius * rings).astype(int)
    sector = np.minimum((turn[near] / (2 * np.pi) * sectors).astype(int), sectors - 1)
    D = np.zeros((rings, sectors)); np.maximum.at(D, (ring, sector), P[near, 2] - floor)
    return D


def ring_key(D):
    """Share of filled cells in each ring: the same whichever way the walker faces."""
    return (D > 0).mean(axis=1)


def place_distance(A, B):
    """(distance, shift): 1 - mean cosine between columns of A and B rolled by `shift`, at the best shift. 0 is identical."""
    a, b = np.linalg.norm(A, axis=0), np.linalg.norm(B, axis=0); n = A.shape[1]
    cosine = (A / np.where(a > 0, a, 1)).T @ (B / np.where(b > 0, b, 1)); both = np.outer(a > 0, b > 0)
    column = np.arange(n); partner = (column[None] - column[:, None]) % n      # row s: column c of A meets column c - s of B
    count = both[column, partner].sum(1)
    mean = np.where(count >= 3, cosine[column, partner].sum(1) / np.maximum(count, 1), -1.0)
    s = int(np.argmax(mean)); return float(1 - mean[s]), s


def loop_candidates(places, times, gap=60.0, nearest=10, limit=0.3):
    """Pairs (k, j, shift, distance), j at least `gap` seconds before k, whose places look alike. One j per k at most."""
    keys = np.array([ring_key(D) for D in places]); out = []
    for k in range(len(places)):
        old = np.flatnonzero(times[k] - np.asarray(times[:k]) >= gap)
        if len(old) == 0:
            continue
        near = old[np.argsort(np.linalg.norm(keys[old] - keys[k], axis=1))[:nearest]]
        (d, shift), j = min(((place_distance(places[k], places[j]), int(j)) for j in near), key=lambda x: x[0][0])
        if d < limit:
            out.append((k, j, shift, d))
    return out
