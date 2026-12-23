"""LiDAR odometry: every sweep registered to a map made of the sweeps before it. Written step by step in Chapter 28.

A pose X is world_from_sensor, 4 x 4, and the first sweep's frame is the world. A twist is six numbers per second,
(rotation vector, velocity), in the sensor's own frame. Points are (n, 3) in metres, times are seconds.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import spires
from .pcd import xyz
from .register import Fit, difference, exp, kabsch, observability, plane_system, transform


def read_sweep(a, near=1.0, far=60.0):
    """Points (n, 3) and times (n,) of one raw sweep: repeated returns, missing returns, the operator (closer than `near`)
    and the thin far field are left out (Section 28.1)."""
    a = a[~spires.dual_duplicate_mask(a)]
    P = xyz(a).astype(np.float64); r = np.linalg.norm(P, axis=1)
    use = np.isfinite(r) & (r >= near) & (r <= far)
    return P[use], a["timestamp"][use].astype(np.float64)


def cube_number(P, cell):
    """One integer for the cube of side `cell` that holds each point: three counts of 21 bits side by side (Section 28.1)."""
    x, y, z = (np.floor(P / cell).astype(np.int64) + (1 << 20)).T
    return (x << 42) | (y << 21) | z


def first_per_cell(P, cell):
    """Index of the first point in every occupied cube of side `cell`, in the order of P (Section 28.1)."""
    return np.sort(np.unique(cube_number(P, cell), return_index=True)[1])


def spread(P, enough):
    """About `enough` points of P, evenly picked; all if there are fewer (Section 28.2 shows that a thousand or two will do)."""
    return P[::max(1, len(P) // enough)]


class LocalMap:
    """The points of past sweeps near the sensor, at most `limit` per cube of side `cell` (Section 28.1)."""

    def __init__(self, cell=1.0, limit=20, radius=80.0):
        self.cell, self.limit, self.radius = cell, limit, radius
        self.points = np.zeros((0, 3)); self.tree = None

    def add(self, P, centre):
        """Add world points P, then forget what is further than `radius` from `centre`."""
        everything = np.vstack([self.points, P])                         # old points first: they are kept first
        cube = cube_number(everything, self.cell)
        order = np.argsort(cube, kind="stable")                          # points of one cube together, oldest first
        c = cube[order]; start = np.searchsorted(c, c)                   # where the cube of each point begins
        keep = np.zeros(len(c), bool); keep[order] = np.arange(len(c)) - start < self.limit
        keep &= np.linalg.norm(everything - centre, axis=1) <= self.radius
        self.points = everything[keep]; self.tree = cKDTree(self.points)

    def planes(self, Q, k=8, reach=1.0, flat=0.1):
        """The plane under each point of Q, from its k nearest map points. Returns the indices of the points of Q that have one
        (k neighbours within `reach`, smallest eigenvalue below `flat` times the middle one), a point on it and its normal."""
        d, j = self.tree.query(Q, k, distance_upper_bound=reach)
        near = np.flatnonzero(np.isfinite(d[:, -1]))
        X = self.points[j[near]]; middle = X.mean(1); X = X - middle[:, None]
        size, axis = np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))
        good = size[:, 0] < flat * size[:, 1]
        return near[good], middle[good], axis[good, :, 0]


def deskew(P, t, t0, twist):
    """Points measured at times t by a sensor moving with a constant twist, as seen from its pose at t0 (Section 28.3)."""
    dt = t - t0
    return Rotation.from_rotvec(np.outer(dt, twist[:3])).apply(P) + np.outer(dt, twist[3:])


def twist_between(A, B, seconds):
    """The constant twist that takes pose A to pose B in the given time."""
    D = np.linalg.inv(A) @ B
    return np.r_[Rotation.from_matrix(D[:3, :3]).as_rotvec(), D[:3, 3]] / seconds


def register_to_map(source, world, guess, huber=0.1, iterations=30, hold=10, tolerance=1e-4):
    """Point-to-plane registration of a sweep to a LocalMap, with Huber weights; returns a Fit (Section 28.1).
    After `hold` iterations the planes are no longer looked up again, so that the last steps solve one fixed problem."""
    T = np.array(guess, float); converged = False
    for it in range(1, iterations + 1):
        if it <= hold:
            i, middle, N = world.planes(transform(T, source))
            if len(i) < 50:
                raise ValueError(f"only {len(i)} points of the sweep lie on a plane of the map")
        r, A = plane_system(transform(T, source[i]), middle, N)
        w = np.minimum(1.0, huber / np.maximum(np.abs(r), 1e-12))
        x = np.linalg.solve(A.T @ (w[:, None] * A), -A.T @ (w * r))
        T = exp(x) @ T
        if np.linalg.norm(x) < tolerance:
            converged = True; break
    S = transform(T, source[i]); r, _ = plane_system(S, middle, N)
    size, axis = np.linalg.eigh(N.T @ N / len(N)); held, motions, centre, arm = observability(S, N)
    return Fit(T, float(np.sqrt(np.mean(r ** 2))), len(i) / len(source), float(size[0]), axis[:, 0], it, converged,
               float(held[0]), motions[:, 0], float(arm), centre)


def ate(X, G):
    """Absolute trajectory error (m): the root mean square distance between the positions of X and of the reference G, after
    the one rigid motion that brings them closest (Section 28.4). Both are (n, 4, 4), pose by pose at the same times."""
    A = kabsch(X[:, :3, 3], G[:, :3, 3], any_turn=True)                    # on a straight walk every turn about it is as good
    return float(np.sqrt(np.mean(np.sum((transform(A, X[:, :3, 3]) - G[:, :3, 3]) ** 2, axis=1))))


def drift(X, G, length, every=10.0):
    """Relative error over stretches of `length` metres of the reference path, one starting every `every` metres.
    Returns (n, 3): where the stretch starts (m), translation error in percent of length, rotation error in degrees."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1))]
    rows = []
    for a in np.searchsorted(s, np.arange(0, s[-1] - length, every)):
        b = np.searchsorted(s, s[a] + length)
        if b == len(s):
            break
        metres, degrees = difference(np.linalg.inv(G[a]) @ G[b], np.linalg.inv(X[a]) @ X[b])
        rows.append((s[a], 100 * metres / length, degrees))
    return np.array(rows).reshape(-1, 3)


def block_bootstrap(x, block=10, draws=2000, seed=0):
    """Standard error of the mean of x, whose neighbours are related: whole blocks of `block` neighbours are redrawn
    (Section 28.4)."""
    rng = np.random.default_rng(seed); n = len(x); starts = np.arange(n - min(block, n) + 1)
    pick = rng.choice(starts, (draws, int(np.ceil(n / block))))[..., None] + np.arange(min(block, n))
    return float(x[pick.reshape(draws, -1)[:, :n]].mean(1).std())


class Odometry:
    """Feed sweeps in order with step(); read .times, .poses and .fits (Chapter 28's build page).
    passes=0: no de-skewing. 1: de-skewed with the last motion. 2: then once more with the motion just found.
    `enough` points of a sweep are registered; all of them go into the map."""

    def __init__(self, cell=0.5, passes=2, enough=1500):
        self.cell, self.passes, self.enough = cell, passes, enough
        self.map = LocalMap(); self.times, self.poses, self.fits = [], [], []
        self.twist = np.zeros(6)

    def step(self, P, t, turn=None):
        """One sweep: points P in the sensor frame, measured at times t. `turn` (3 x 3) replaces the guessed rotation since
        the last sweep by one that somebody else measured, a gyroscope for example."""
        t0 = float(np.median(t)); X = np.eye(4)
        if self.poses:
            dt = t0 - self.times[-1]
            if turn is not None:
                self.twist[:3] = Rotation.from_matrix(turn).as_rotvec() / dt
            X = self.place(P, t, t0, self.poses[-1] @ exp(self.twist * dt))
            if len(self.poses) == 1 and self.passes:                     # only now is the motion of the first sweep known
                self.map = LocalMap(); self.map.add(self.ready(*self.first, self.times[0]), np.zeros(3))
                X = self.place(P, t, t0, X)
        else:
            self.first = P, t
        self.map.add(transform(X, self.ready(P, t, t0)), X[:3, 3])
        self.times.append(t0); self.poses.append(X)
        return X

    def place(self, P, t, t0, X):
        """Register the sweep to the map from the guess X; the twist follows from the pose found."""
        for _ in range(max(self.passes, 1)):
            fit = register_to_map(spread(self.ready(P, t, t0), self.enough), self.map, X)
            X = fit.T; self.twist = twist_between(self.poses[-1], X, t0 - self.times[-1])
        self.fits = self.fits[:len(self.poses) - 1] + [fit]
        return X

    def ready(self, P, t, t0):
        """The sweep as the map and the registration get it: de-skewed with the present twist, then thinned."""
        Q = deskew(P, t, t0, self.twist) if self.passes else P
        return Q[first_per_cell(Q, self.cell)]
