"""From raw sweeps and a raw IMU to a scored map and a mesh. Written in Chapter 40.

    python -m recon3d.pipeline OUT_DIR [--sequence kb04] [--first 0] [--count 600] ...

Five stages, each a function from arrays to arrays, each kept in OUT_DIR as one .npz file:

    track    sweeps, IMU        -> t (n,), X (n, 4, 4) map from base, evidence per sweep
    loops    t, X, sweeps       -> X (n, 4, 4) again, the edges and their weights
    points   t, X, sweeps       -> one point per voxel (m, 3), and the returns in it
    surface  t, X, sweeps       -> triangles
    score    all of them        -> numbers; reads the reference and the survey, which
                                   nothing before it does

Map frame: metres, z up, the origin at the first pose. Times: seconds since 1970, float64.
A pose belongs to the median return of its sweep. A run that was stopped goes on where it
was, and a stage whose settings did not change is read from its file.
"""
import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from recon3d import spires as SP
from recon3d.accumulate import accumulate
from recon3d.cloud import thin
from recon3d.coarse import coarse
from recon3d.deskew import gyro_poses, integrate, place
from recon3d.graph import (
    Edge,
    carry,
    describe_place,
    keyframes,
    loop_candidates,
    odometry_edges,
    solve_robust,
)
from recon3d.imu import rotation_between, small_changes
from recon3d.inertial import InertialOdometry, State, preintegrate, steps
from recon3d.metrics import block_key, paired_boot
from recon3d.odometry import Odometry, read_sweep
from recon3d.pcd import read_pcd, xyz
from recon3d.register import icp, kabsch, transform
from recon3d.runrec import RunRecord
from recon3d.se3 import make
from recon3d.tsdf import fuse, mesh
from recon3d.voxels import pack

VERSION = 2  # raise it when a change of the code changes what a stage returns
T_IMU_LIDAR = np.linalg.inv(SP.T_BASE_IMU) @ SP.T_BASE_LIDAR


@dataclass(frozen=True)
class Settings:
    """Every number a run depends on. Metres, seconds, degrees."""

    sequence: str = "kb04"
    first: int = 0  # the sweep to start with
    count: int = 0  # sweeps to use, 0: all
    # track
    cell: float = 0.5  # one point per cube goes into the registration
    sigma: float = 0.05  # a point's distance from its plane
    enough: int = 1500  # points registered per sweep
    renew: float = 0.3  # the local map gets a sweep after this much motion
    worst_rms: float = 0.20  # a registration beyond these two is not used
    least_overlap: float = 0.30
    patience: float = 2.0  # lost after this long without a usable sweep
    save_every: int = 500  # sweeps between two savings of the tracker
    # loops
    key_distance: float = 1.0
    key_angle: float = 15.0
    around: int = 2  # sweeps on either side that join a keyframe's submap
    gap: float = 60.0  # a revisit is at least this much later
    alike: float = 0.3  # descriptor distance of a candidate
    same: float = 0.6  # share of a submap that must lie on the other
    sd_place: float = 0.05
    sd_turn: float = 0.5
    # points and surface
    every: int = 5
    voxel: float = 0.10
    mesh_voxel: float = 0.05
    trunc: float = 0.15
    least_weight: int = 3  # updates a voxel needs to carry a surface
    tile: float = 10.0


# ------------------------------------------------------------------ what comes in


def check_sweep(P, t, before=-np.inf):
    """Refuse a sweep that later stages would accept and turn into a wrong map."""
    if t.dtype != np.float64 or P.shape != (len(t), 3):
        raise ValueError(f"points {P.shape} and times {t.shape} of type {t.dtype}")
    if len(P) < 1000:
        raise ValueError(f"only {len(P)} returns between 1 and 60 m")
    if not np.isfinite(P).all() or not 0.05 < np.ptp(t) < 0.2:
        raise ValueError(f"a turn of {np.ptp(t):.3f} s, or points not finite")
    if np.median(t) <= before:
        raise ValueError("the sweep is not later than the one before")
    key = np.sort(pack(np.floor(P / 1e-3 + 0.5).astype(np.int64)))
    twins = np.mean(key[1:] == key[:-1])
    if twins > 0.01:
        raise ValueError(f"{twins:.0%} of the returns are copies")


def check_imu(t, a, w):
    """Refuse an IMU recording in other units, or with holes."""
    force = np.median(np.linalg.norm(a, axis=1))
    rate = np.median(np.linalg.norm(w, axis=1))
    if not np.all(np.diff(t) > 0) or np.diff(t).max() > 0.02:
        raise ValueError(f"times go back, or leave {np.diff(t).max():.3f} s out")
    if not 9.3 < force < 10.3:
        raise ValueError(f"median specific force {force:.3g}, not about 9.8 m/s^2")
    if rate > 2:
        raise ValueError(f"median turn rate {rate:.3g} rad/s, too fast for a walk")


class TooStill(ValueError):
    """The sensor turned too little for its mounting and clock to be judged."""


def check_sensors(sweeps, imu, mount, most_angle=10.0, most_late=0.03, least_turn=3.0):
    """Compare the turns of a few seconds of sweeps [(P, t)] with the gyroscope's.

    Returns how far the mounting is off (degrees) and how late the LiDAR's clock is (s).
    Raises ValueError if either is more than allowed, and TooStill if the turns about the
    second most used axis stay below least_turn (deg/s, RMS)."""
    times = [float(np.median(t)) for _, t in sweeps]
    pairs, span = list(zip(times, times[1:])), np.diff(times)[:, None]
    turn = lambda R: Rotation.from_matrix(R).as_rotvec() / span
    gyro = turn(np.array([preintegrate(*steps(*imu, a, b)[1:]).R for a, b in pairs]))
    second = np.degrees(np.linalg.svd(gyro, compute_uv=False)[1] / len(gyro) ** 0.5)
    if second < least_turn:
        raise TooStill(f"only {second:.1f} deg/s about a second axis, too still to judge")
    o = Odometry()
    for P, t in sweeps:
        o.step(P, t)
    X = np.array(o.poses)[:, :3, :3]
    lidar = turn(np.einsum("nji,njk->nik", X[:-1], X[1:])) @ mount[:3, :3].T
    off = Rotation.from_matrix(rotation_between(gyro, lidar)).magnitude()
    if np.degrees(off) > most_angle:
        raise ValueError(
            f"LiDAR and gyroscope turn about axes {np.degrees(off):.0f} deg apart"
        )
    change = np.gradient(lidar, np.mean(pairs, axis=1), axis=0)
    late = float(small_changes(gyro[1:-1], lidar[1:-1], change[1:-1])[3])
    if abs(late) > most_late:
        raise ValueError(f"the LiDAR's clock is {1000 * late:.0f} ms late")
    return np.degrees(off), late


# ------------------------------------------------------------------ track


class Lost(RuntimeError):
    """No sweep could be registered for longer than the settings allow."""


@dataclass
class Evidence:
    """What is kept of a Fit when the tracker is saved."""

    rms: float
    overlap: float
    weakest: float
    least: float


class Tracker(InertialOdometry):
    """Chapter 29's odometry, which does not believe a bad registration."""

    def __init__(self, imu, mount, s=Settings()):
        super().__init__(imu, mount, cell=s.cell, sigma=s.sigma, enough=s.enough)
        self.s, self.refused, self.renewed = s, [], None

    def step(self, P, t):
        try:
            super().step(P, t)
        except ValueError as why:  # too few planes under the sweep
            if not self.states:
                raise
            self.refuse(float(np.median(t)), str(why))

    def remember(self, t0, x, C, Q):
        """Called with every new state. After a bad one the last good state stays, and
        the next forecast starts from there."""
        if self.states:
            fit = self.fits[-1]
            if fit.rms > self.s.worst_rms or fit.overlap < self.s.least_overlap:
                self.fits.pop()
                self.refuse(t0, f"rms {fit.rms:.2f} m, overlap {fit.overlap:.2f}")
                return
        self.times.append(t0)
        self.states.append(x)
        self.covariances.append(C)
        if len(self.times) < 20 or self.moved(x) > self.s.renew:
            self.map.add(Q @ x.R.T + x.p, x.p)
            self.renewed = x

    def moved(self, x):
        """Metres since the map last got a sweep. A turn counts as the way of a point
        2 m off."""
        turn = Rotation.from_matrix(self.renewed.R.T @ x.R).magnitude()
        return np.linalg.norm(x.p - self.renewed.p) + 2 * turn

    def refuse(self, t0, why):
        self.refused.append((t0, why))
        if t0 - self.times[-1] > self.s.patience:
            raise Lost(f"no usable sweep since {self.times[-1]:.2f}; last: {why}")


def found(o):
    """A tracker's trajectory so far (of the IMU), and the evidence for each pose."""
    fits = [(f.rms, f.overlap, f.weakest, f.least) for f in o.fits]
    return dict(
        t=np.array(o.times),
        poses=np.array([make(x.R, x.p) for x in o.states]),
        evidence=np.array([(np.nan,) * 4] + fits),
        gravity=np.array([x.g for x in o.states]),
        refused=np.array([a for a, _ in o.refused]),
    )


def save(o, file, following):
    """What a tracker needs for sweep number `following`, and what it has found."""
    x, r = o.states[-1], o.renewed
    write(
        file,
        following=following,
        points=o.map.points,
        C=o.covariances[-1],
        last=np.r_[x.R.ravel(), x.v, x.p, x.bg, x.ba, x.g],
        renewed=np.r_[r.R.ravel(), r.p],
        **found(o),
    )


def load(file, imu, mount, s):
    """The tracker as it was saved, and the number of the next sweep."""
    z, o = dict(np.load(file)), Tracker(imu, mount, s)
    q, r = z["last"], z["renewed"]
    o.map.add(z["points"], r[9:])
    o.renewed = State(r[:9].reshape(3, 3), np.zeros(3), r[9:])
    o.states = [
        State(T[:3, :3], np.zeros(3), T[:3, 3], g=g)
        for T, g in zip(z["poses"], z["gravity"])
    ]
    o.states[-1] = State(q[:9].reshape(3, 3), *q[9:].reshape(5, 3))
    o.times, o.covariances = z["t"].tolist(), [z["C"]]
    o.fits = [Evidence(*e) for e in z["evidence"][1:]]
    o.refused = [(a, "before the restart") for a in z["refused"]]
    return o, int(z["following"])


def levelled(poses, gravity):
    """IMU poses in the frame of the first one -> base poses in the map frame."""
    down = gravity / np.linalg.norm(gravity)
    up = Rotation.align_vectors([[0, 0, -1.0]], [down])[0].as_matrix()
    X = make(up, np.zeros(3)) @ poses @ np.linalg.inv(SP.T_BASE_IMU)
    X[:, :3, 3] -= X[0, :3, 3]
    return X


def track(s, sweeps, imu, saved=None, log=print):
    """Raw sweeps and IMU -> t, X (map from base), evidence, times of refused sweeps.

    saved: the file in which the tracker is kept every s.save_every sweeps."""
    check_imu(*imu)
    end = min(len(sweeps), s.first + s.count) if s.count else len(sweeps)
    if saved and saved.exists():
        o, begin = load(saved, imu, T_IMU_LIDAR, s)
        log(f"going on with sweep {begin}")
    else:
        o, begin = Tracker(imu, T_IMU_LIDAR, s), s.first
    before = now = o.times[-1] if o.times else -np.inf
    clock, lost = time.perf_counter(), ""
    for k in range(begin, end):
        P, t = read_sweep(sweeps[k])
        if k == s.first and t.min() < imu[0][0]:  # it began before the IMU did
            continue
        now = np.median(t) if len(t) else now + 0.1
        try:
            try:
                check_sweep(P, t, before)
                before = now
                o.step(P, t)
            except ValueError as why:
                if not o.states:
                    raise
                o.refuse(now, str(why))
        except Lost as why:
            lost = str(why)
            log("LOST:", lost)
            break
        if saved and (k + 1) % s.save_every == 0 and o.states:
            save(o, saved, k + 1)
            each = (time.perf_counter() - clock) / (k + 1 - begin)
            log(f"sweep {k + 1}: {each:.3f} s each, {len(o.refused)} refused")
    z = found(o)
    X = levelled(z.pop("poses"), z.pop("gravity")[-1])
    x = o.states[-1]
    return z | dict(X=X, lost=lost, offered=end - s.first, bias=np.r_[x.bg, x.ba])


# ------------------------------------------------------------------ loops


def between(G, t):
    """Poses at the times t from poses G at equal steps over the span of t, each matrix
    blended from its two neighbours."""
    x = (t - t.min()) / np.ptp(t) * (len(G) - 1)
    k = np.minimum(x.astype(int), len(G) - 2)
    b = (x - k)[:, None, None]
    return (1 - b) * G[k] + b * G[k + 1]


class Placed:
    """The sweeps of a trajectory in the map frame, each return with its own pose."""

    def __init__(self, sweeps, imu, t, X):
        self.sweeps, self.t, self.X = sweeps, t, X
        self.turned = integrate(imu[0], imu[2])
        self.number = np.searchsorted(sweeps.t, t, "right") - 1

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        """The returns of pose i's sweep (n, 3), and where the LiDAR was for each."""
        P, t = read_sweep(self.sweeps[self.number[i]])
        grid = np.linspace(t.min(), t.max(), 101)
        G = between(gyro_poses(self.t, self.X, self.turned, grid), t)
        ok = np.isfinite(G[:, 0, 0])
        return place(P[ok], G[ok]), (G[ok] @ SP.T_BASE_LIDAR)[:, :3, 3]


def agreement(placed, i, j, reach=0.1):
    """Share of sweep i's points that have a point of sweep j within `reach`."""
    A, B = thin(placed[i][0], 0.1), placed[j][0]
    return float(np.mean(cKDTree(B).query(A, distance_upper_bound=reach)[0] < reach))


def check_poses(placed, later=10, places=20, least=0.15):
    """Refuse poses under which sweeps a second apart do not show the same walls.

    Returns the median share of a sweep that lies on the other one."""
    some = np.linspace(0, len(placed) - later - 1, places).astype(int)
    share = float(np.median([agreement(placed, i + later, i) for i in some]))
    if share < least:
        raise ValueError(f"sweeps {later} apart agree in {share:.0%} of their points")
    return share


def submap(placed, i, around, cell=0.2):
    """The sweeps around pose i as one cloud, its origin at the sensor, its axes the
    map's."""
    near = range(max(i - around, 0), min(i + around + 1, len(placed)))
    return thin(np.vstack([placed[j][0] for j in near]) - placed.X[i, :3, 3], cell)


def verify(A, B, guesses, same, reach=0.2):
    """Register submap A to B from several guesses. Returns the best T_B_A and the share
    of A that then lies within `reach` of B."""
    tree, best = cKDTree(B), (None, 0.0)
    for guess in guesses:
        if callable(guess):  # an expensive one, for when the others have failed
            if best[1] >= same:
                break
            guess = guess()
        try:
            T = icp(A, B, guess, max_distance=1.0, iterations=30, tolerance=1e-4).T
            T = icp(A, B, T, max_distance=0.3, iterations=30, tolerance=1e-4).T
        except (ValueError, np.linalg.LinAlgError):
            continue
        d = tree.query(transform(T, A), distance_upper_bound=reach)[0]
        if np.mean(d < reach) > best[1]:
            best = T, float(np.mean(d < reach))
    return best


def close_loops(s, placed, log=print):
    """Find places passed twice, measure how the two visits lie to each other, and bend
    the trajectory to fit."""
    t, X = placed.t, placed.X
    key = keyframes(X, s.key_distance, np.radians(s.key_angle))
    Xk = X[key]
    sub = [submap(placed, i, s.around) for i in key]
    places = np.array([describe_place(q) for q in sub])
    found = loop_candidates(places, t[key], s.gap, limit=s.alike)
    log(f"{len(key)} keyframes, {len(found)} candidates")
    sigma = np.r_[[s.sd_place] * 3, np.radians([s.sd_turn] * 3)]
    loops, shares = [], []
    for a, b, shift, _ in found:
        here = make(np.eye(3), Xk[a, :3, 3] - Xk[b, :3, 3])
        turn = Rotation.from_euler("z", -2 * np.pi * shift / 60).as_matrix()
        guesses = [here, make(turn, np.zeros(3)), lambda: coarse(sub[a], sub[b])]
        T, share = verify(sub[a], sub[b], guesses, s.same)
        shares.append(share)
        if share >= s.same:  # from the map's axes back to those of the two poses
            Ra, Rb = (make(Xk[i, :3, :3], np.zeros(3)) for i in (a, b))
            loops.append(Edge(b, a, np.linalg.inv(Rb) @ T @ Ra, sigma, loop=True))
    chain = odometry_edges(Xk, sigma)
    solution, _ = solve_robust(chain + loops, Xk)
    weights = solution.weights[len(chain) :]
    log(f"{len(loops)} verified, {int(np.sum(weights == 0))} of them switched off")
    if len(loops) >= 10 and np.mean(weights) < 0.5:
        raise ValueError("most loops contradict the odometry and each other")
    return dict(
        X=carry(X, key, solution.X),
        keyframes=key,
        ends=np.array([(e.i, e.j) for e in loops], int).reshape(-1, 2),
        Z=np.array([e.Z for e in loops]).reshape(-1, 4, 4),
        weights=weights,
        shares=np.array(shares),
        cost=solution.cost,
        freedom=solution.freedom,
    )


# ------------------------------------------------------------------ points and surface


def points(s, placed):
    """One point per voxel from every s.every-th sweep, and the returns in it."""
    clouds = (placed[i][0] for i in range(0, len(placed), s.every))
    m = accumulate(clouds, s.voxel)
    return dict(P=m.means(), count=m.count)


def one_tile(s, rays, lo, hi, batch=500_000):
    """Fuse the rays (n, 6) of a tile and mesh its voxel columns lo to hi. hi is the
    first column of the next tile, so that no gap is left between them."""
    key, total, W = np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    for a in range(0, len(rays), batch):
        O, P = np.hsplit(rays[a : a + batch], 2)
        k, d, w = fuse(O, P, s.mesh_voxel, s.trunc)
        key, row = np.unique(np.r_[key, k], return_inverse=True)
        total = np.bincount(row, np.r_[total, d * w])
        W = np.bincount(row, np.r_[W, w])
    return mesh(key, total / W, W, lo, hi, s.mesh_voxel, s.trunc, least=s.least_weight)


def surface(s, placed, folder, inside=(-np.inf, -np.inf, np.inf, np.inf)):
    """Triangles from fused distances, one ground tile at a time. Meanwhile the rays wait
    on disk, sorted by tile. inside: the part of the ground to mesh, x0, y0, x1, y1."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    file = lambda c: folder / f"rays_{c[0]}_{c[1]}.f32"
    halo, started = s.trunc + 2 * s.mesh_voxel, set()
    for i in range(0, len(placed), s.every):
        P, O = placed[i]
        lo = np.floor((P[:, :2] - halo) / s.tile).astype(int)
        hi = np.floor((P[:, :2] + halo) / s.tile).astype(int)
        corners = [lo, hi, np.c_[lo[:, 0], hi[:, 1]], np.c_[hi[:, 0], lo[:, 1]]]
        for c in np.unique(np.vstack(corners), axis=0):
            if np.any((c + 1) * s.tile <= inside[:2]) or np.any(c * s.tile >= inside[2:]):
                continue
            mine = np.all((lo <= c) & (c <= hi), axis=1)  # at an edge: in both tiles
            with open(file(c), "ab" if tuple(c) in started else "wb") as f:
                np.hstack([O[mine], P[mine]]).astype(np.float32).tofile(f)
            started.add(tuple(c))
    V, F, before = [np.zeros((0, 3))], [np.zeros((0, 3), int)], 0
    n = int(round(s.tile / s.mesh_voxel))
    for c in sorted(started):
        rays = np.fromfile(file(c), np.float32).reshape(-1, 6).astype(np.float64)
        try:
            v, f = one_tile(s, rays, np.array(c) * n, (np.array(c) + 1) * n)
        except ValueError:  # from marching cubes: no surface in this tile
            continue
        V.append(v)
        F.append(f + before)
        before += len(v)
    return dict(V=np.vstack(V).astype(np.float32), F=np.vstack(F).astype(np.int32))


def sample(V, F, area=0.0025, seed=0, batch=1_000_000):
    """Random points on the triangles, on average one per `area` (m^2)."""
    rng, out = np.random.default_rng(seed), [np.zeros((0, 3))]
    for k in range(0, len(F), batch):
        a, b, c = np.moveaxis(V[F[k : k + batch]].astype(np.float64), 1, 0)
        size = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        many = np.floor(size / area + rng.random(len(a))).astype(int)
        j = np.repeat(np.arange(len(a)), many)
        u, v = rng.random((2, len(j), 1))
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        out.append(a[j] + u * (b[j] - a[j]) + v * (c[j] - a[j]))
    return np.vstack(out)


# ------------------------------------------------------------------ score


def against_reference(t, X, reference):
    """The motion from the map frame to the reference's, and the position error of every
    pose after it (m; NaN where there is no reference)."""
    G = SP.interp(*reference, t)
    known = np.isfinite(G[:, 0, 0])
    A = kabsch(X[known, :3, 3], G[known, :3, 3], any_turn=True)
    return A, np.linalg.norm(transform(A, X[:, :3, 3]) - G[:, :3, 3], axis=1)


def nearest(clouds, others, cap=0.5, side=40.0):
    """For every cloud of a list the distance from each point to the nearest of `others`,
    `cap` if none is closer. Only one ground square's search tree is in memory at a time,
    and it serves all the clouds."""
    square = [np.floor(P[:, :2] / side).astype(np.int64) for P in clouds]
    out = [np.full(len(P), cap) for P in clouds]
    for c in np.unique(np.vstack(square), axis=0):
        lo, hi = c * side - cap, (c + 1) * side + cap
        near = np.all((others[:, :2] > lo) & (others[:, :2] < hi), axis=1)
        if not near.any():
            continue
        Q = others[near].astype(np.float64)
        tree = cKDTree(Q, balanced_tree=False, compact_nodes=False)
        for P, k, d in zip(clouds, square, out):
            mine = np.all(k == c, axis=1)
            e = tree.query(P[mine], distance_upper_bound=cap, workers=4)[0]
            d[mine] = np.minimum(e, cap)
    return out


def survey_near(file, lo, hi, block=10_000_000):
    """The points of a survey file inside a box on the ground, read block by block."""
    a, out = read_pcd(file), []
    for k in range(0, len(a), block):
        P = xyz(a[k : k + block]).astype(np.float32)
        out.append(P[np.all((P[:, :2] > lo) & (P[:, :2] < hi), axis=1)])
    return np.concatenate(out)


def one_per_voxel(P, cell, block=10_000_000):
    """The first point of P in every cube of side `cell`, block by block, because a
    survey in float64 with the cubes' numbers takes several times its own memory."""
    first = lambda Q: np.unique(
        pack(np.floor(Q / cell).astype(np.int64)), return_index=True
    )[1]
    parts = []
    for k in range(0, len(P), block):
        Q = P[k : k + block].astype(np.float64)
        parts.append(Q[np.sort(first(Q))])
    Q = np.concatenate(parts)
    return Q[first(Q)]


def score(clouds, path, survey, thresholds=(0.05, 0.10), within=15.0, side=40.0):
    """Precision and recall of maps of one walk, {name: points in the reference's frame},
    and how much each differs from the first, with the standard error of the difference
    over ground squares. Recall counts the survey within `within` of the path."""
    lo, hi = path.min(0)[:2] - within, path.max(0)[:2] + within
    box = np.all((survey[:, :2] > lo) & (survey[:, :2] < hi), axis=1)
    near = one_per_voxel(survey[box], 0.1)
    d = cKDTree(path).query(near, distance_upper_bound=within, workers=4)[0]
    near = near[d < within]
    out, hits, first = {}, {}, next(iter(clouds))
    for (name, P), d in zip(clouds.items(), nearest(list(clouds.values()), survey)):
        found = nearest([near], P)[0]
        hits[name] = {}
        for tau in thresholds:
            hits[name][f"precision {tau}"] = block_key(P, side), d < tau
            hits[name][f"recall {tau}"] = block_key(near, side), found < tau
        out[name] = {q: float(np.mean(hit)) for q, (_, hit) in hits[name].items()}
        for q in hits[name] if name != first else ():
            (ka, a), (kb, b) = hits[first][q], hits[name][q]
            out[name]["change of " + q] = out[name][q] - out[first][q]
            A, B = np.nan, np.nan  # an error bar from a few squares says nothing
            if min(len(np.unique(ka)), len(np.unique(kb))) >= 10:
                A, B = paired_boot([ka, kb], [a, b])
            out[name]["se of " + q] = float(np.std(B - A))
    return out


# ------------------------------------------------------------------ all of it


def write(file, **arrays):
    """An .npz that is either complete or not there."""
    part = Path(file).with_suffix(".part")
    with open(part, "wb") as f:
        np.savez(f, **arrays)
    os.replace(part, file)


def stage(out, name, needs, make, log=print):
    """What make(key) returns, read from OUT/name.npz if that was made from the same
    settings and the same earlier stages."""
    text = json.dumps(needs | dict(version=VERSION), sort_keys=True)
    key, file = hashlib.sha256(text.encode()).hexdigest()[:16], Path(out) / f"{name}.npz"
    if file.exists():
        z = dict(np.load(file))
        if str(z["made_from"]) == key:
            log(f"{name}: read from {file.name}")
            return z
    clock = time.perf_counter()
    z = make(key)
    z = z | dict(made_from=key, seconds=time.perf_counter() - clock)
    write(file, **z)
    log(f"{name}: {z['seconds']:.0f} s")
    return z


def build(out, s, sweeps, imu, log=print):
    """The four stages that make the map. They read the raw files and nothing else."""
    d, out = asdict(s), Path(out)
    needs = lambda names, **earlier: {n: d[n] for n in names.split()} | earlier

    def begin(key):
        check_imu(*imu)
        for k in range(s.first + 1, len(sweeps) - 49, 50):
            some = [read_sweep(sweeps[i]) for i in range(k, k + 50)]
            try:
                off, late = check_sensors(some, imu, T_IMU_LIDAR)
            except TooStill:  # look at the next five seconds
                continue
            log(f"axes {off:.1f} deg apart, LiDAR {1000 * late:.0f} ms late")
            break
        else:
            log("mounting and clock NOT CHECKED: the sensor turns too little")
        return track(s, sweeps, imu, out / f"tracker-{key}.npz", log)

    a = stage(
        out,
        "track",
        needs("sequence first count cell sigma enough renew worst_rms least_overlap")
        | needs("patience"),
        begin,
        log,
    )

    def bend(key):
        placed = Placed(sweeps, imu, a["t"], a["X"])
        log(f"sweeps a second apart agree in {check_poses(placed):.0%} of their points")
        return close_loops(s, placed, log)

    b = stage(
        out,
        "loops",
        needs("key_distance key_angle around gap alike same sd_place sd_turn")
        | dict(track=str(a["made_from"])),
        bend,
        log,
    )
    placed, loops = Placed(sweeps, imu, a["t"], b["X"]), str(b["made_from"])
    c = stage(
        out,
        "points",
        needs("every voxel", loops=loops),
        lambda key: points(s, placed),
        log,
    )
    m = stage(
        out,
        "surface",
        needs("every mesh_voxel trunc least_weight tile", loops=loops),
        lambda key: surface(s, placed, out / "tiles"),
        log,
    )
    return a, b, c, m


def evaluate(out, s, sweeps, imu, built, log=print):
    """Compare what build() made with the reference and the survey, and with the maps
    that the odometry alone and the reference itself would have given."""
    (a, b, c, m), d = built, dict(every=s.every, voxel=s.voxel)
    folder = SP.seq_dir(s.sequence) / "processed/trajectory"
    reference = SP.tum(folder / "gt-tum.txt")
    G = SP.interp(*reference, a["t"])
    known = np.isfinite(G[:, 0, 0])
    origin = dict(d, track=str(a["made_from"]))
    other = lambda t, X: lambda key: points(s, Placed(sweeps, imu, t, X))
    open_ = stage(out, "points_open", origin, other(a["t"], a["X"]), log)
    ideal = dict(origin, poses="reference")
    best = stage(out, "points_reference", ideal, other(a["t"][known], G[known]), log)
    A, e = against_reference(a["t"], a["X"], reference)
    B, f = against_reference(a["t"], b["X"], reference)
    write(Path(out) / "errors.npz", t=a["t"], odometry=e, closed=f, A=A, B=B)
    maps = {
        "reference poses": best["P"],
        "odometry": transform(A, open_["P"]),
        "loops closed": transform(B, c["P"]),
        "mesh": transform(B, sample(m["V"], m["F"])),
    }
    way = G[known][:, :3, 3]
    lo = np.min([P.min(0) for P in maps.values()] + [way.min(0) - 15], axis=0)[:2] - 1
    hi = np.max([P.max(0) for P in maps.values()] + [way.max(0) + 15], axis=0)[:2] + 1
    survey = survey_near(SP.tls_path(s.sequence), lo, hi)
    rms = lambda e: float(np.sqrt(np.nanmean(e**2)))
    stages = dict(track=a, loops=b, points=c, surface=m)
    return dict(
        offered=int(a["offered"]),
        poses=len(a["t"]),
        refused=len(a["refused"]),
        lost=str(a["lost"]),
        path_m=float(np.linalg.norm(np.diff(way, axis=0), axis=1).sum()),
        ate_m={"odometry": rms(e), "loops closed": rms(f)},
        worst_m={"odometry": float(np.nanmax(e)), "loops closed": float(np.nanmax(f))},
        loops=dict(
            candidates=len(b["shares"]),
            verified=len(b["ends"]),
            used=int(np.sum(b["weights"] > 0)),
            cost=float(b["cost"]),
            freedom=int(b["freedom"]),
        ),
        returns=int(c["count"].sum()),
        points=len(c["P"]),
        triangles=len(m["F"]),
        seconds={name: float(z["seconds"]) for name, z in stages.items()},
        maps=score(maps, way, survey),
    )


def run(out, s, log=print):
    """Build, evaluate, and leave a record of what was run on what."""
    folder = SP.seq_dir(s.sequence)
    inputs = [folder / "raw/lidar-clouds.zip", folder / "raw/imu.csv"]
    with RunRecord(out, asdict(s), inputs) as record:
        sweeps, imu = SP.Sweeps(s.sequence), SP.imu(s.sequence)
        built = build(out, s, sweeps, imu, log)
        result = evaluate(out, s, sweeps, imu, built, log)
        record.extra.update(result)
        (Path(out) / "result.json").write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="From raw sweeps and IMU to a scored map.")
    p.add_argument("out")
    for name, default in asdict(Settings()).items():
        option = "--" + name.replace("_", "-")
        p.add_argument(option, type=type(default), default=default)
    chosen = vars(p.parse_args())
    result = run(chosen.pop("out"), Settings(**chosen), lambda *x: print(*x, flush=True))
    print(json.dumps(result, indent=1))
