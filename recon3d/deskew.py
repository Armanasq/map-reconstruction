"""Motion within one sweep: what it does to the returns, and how to take it out. Written in Chapter 14.

Frames: `p` holds points in the LiDAR's axes, a pose is base to world, and the body rates v (m/s) and w (rad/s) are along
the base's axes. Times in seconds.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from . import spires as SP
from .pcd import xyz


def returns(sweep, nearest=1.0, farthest=60.0):
    """The usable returns of a raw sweep: points (n, 3), times (n,), ranges (n,). Second copies and far or empty slots go."""
    sweep = sweep[~SP.dual_duplicate_mask(sweep)]
    p = xyz(sweep).astype(np.float64)
    r = np.linalg.norm(p, axis=1)
    use = np.isfinite(r) & (r >= nearest) & (r <= farthest)
    return p[use], sweep["timestamp"][use].astype(np.float64), r[use]


def place(p, poses, mount=SP.T_BASE_LIDAR):
    """World coordinates of the points p, each with its own base pose: poses (n, 4, 4), or one (4, 4) for all."""
    G = poses @ mount
    return np.einsum("...ij,...j->...i", G[..., :3, :3], p) + G[..., :3, 3]


def mean_rates(ts, T, t0, t1):
    """The constant v and w that lead from the pose at t0 to the pose at t1."""
    G0, G1 = SP.interp(ts, T, [t0, t1])
    half = Rotation.from_matrix(G0[:3, :3].T @ G1[:3, :3]).as_rotvec() / 2
    middle = G0[:3, :3] @ Rotation.from_rotvec(half).as_matrix()
    v = middle.T @ (G1[:3, 3] - G0[:3, 3]) / (t1 - t0)
    return v, 2 * half / (t1 - t0)


def displacement(p, late, v, w, mount=SP.T_BASE_LIDAR):
    """To first order, how far (base axes) a point moves when its pose is taken `late` seconds after its return."""
    b = p @ mount[:3, :3].T + mount[:3, 3]
    return late[:, None] * (v + np.cross(w, b))


def bin_centres(t, K):
    """For each time, the centre of its bin when the span of t is cut into K equal bins."""
    edges = np.linspace(t.min(), t.max(), K + 1)
    b = np.clip(np.searchsorted(edges, t, "right") - 1, 0, K - 1)
    return (edges[b] + edges[b + 1]) / 2


def constant_velocity(ts, T, t):
    """Poses at the times t, interpolated between the poses at the first and the last of them only."""
    ends = np.array([t.min(), t.max()])
    return SP.interp(ends, SP.interp(ts, T, ends), t, max_gap=np.inf)


def integrate(tg, rate):
    """The orientation a gyroscope turns through from its first sample on: a function of time (a SciPy Slerp).

    tg (n,) and rate (n, 3) in rad/s. Between samples k and k + 1 the rate is taken as the mean of the two.
    """
    step = Rotation.from_rotvec((rate[:-1] + rate[1:]) / 2 * np.diff(tg)[:, None])
    q = np.empty((len(tg), 4))
    x, y, z, w = q[0] = 0.0, 0.0, 0.0, 1.0
    for k, (a, b, c, d) in enumerate(step.as_quat().tolist(), 1):       # q <- q * step, the Hamilton product of Chapter 4
        x, y, z, w = w * a + x * d + y * c - z * b, w * b - x * c + y * d + z * a, w * c + x * b - y * a + z * d, w * d - x * a - y * b - z * c
        q[k] = x, y, z, w
    return Slerp(tg, Rotation.from_quat(q))


def gyro_poses(ts, T, turned, t, max_gap=0.15, imu=SP.T_BASE_IMU):
    """Poses at the times t that pass through the trajectory's poses and turn between them as the gyroscope did.

    turned: integrate() of the gyroscope. Positions are those of SP.interp, and so are the times without a pose (NaN).
    """
    G = SP.interp(ts, T, t, max_gap)
    j = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
    i = j - 1
    ok = np.isfinite(G[:, 0, 0]) & (ts[i] >= turned.times[0]) & (ts[j] <= turned.times[-1])
    i, j, t = i[ok], j[ok], np.asarray(t)[ok]
    A = Rotation.from_matrix(imu[:3, :3])                                          # IMU axes to base axes
    start = turned(ts[i]).inv()
    part = A * (start * turned(t)) * A.inv()
    whole = A * (start * turned(ts[j])) * A.inv()
    Ri, Rj = Rotation.from_matrix(T[i, :3, :3]), Rotation.from_matrix(T[j, :3, :3])
    miss = (whole.inv() * Ri.inv() * Rj).as_rotvec()                                # what the gyroscope leaves at the next pose
    share = ((t - ts[i]) / (ts[j] - ts[i]))[:, None]
    G[ok, :3, :3] = (Ri * part * Rotation.from_rotvec(share * miss)).as_matrix()
    G[~ok] = np.nan
    return G


def slots(p, ring, step=0.6):
    """The firing (0 to 599) of each return of a sweep, and the phase (64,) of each ring in degrees (Section 14.6)."""
    az = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360
    total = np.zeros(64, complex)
    np.add.at(total, ring, np.exp(2j * np.pi * az / step))
    phase = np.angle(total) / (2 * np.pi) * step
    return np.round((az - phase[ring]) / step).astype(int) % 600, phase
