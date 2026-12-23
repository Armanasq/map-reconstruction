"""Inertial measurements between two sweeps, and an odometry that uses them. Written step by step in Chapter 29.

The state is the IMU's: orientation R (world from IMU), velocity v and position p, the two biases, and gravity g as it lies in
the world. Errors are 18 numbers in the order rotation, velocity, position, gyroscope bias, accelerometer bias, gravity; the
rotation error sits on the right, R exp(e). a is specific force (m/s^2), w is angular rate (rad/s), both in the IMU's axes.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .estimate import update
from .odometry import LocalMap, Odometry, deskew, first_per_cell, spread, twist_between
from .register import Fit, observability, transform
from .se3 import exp_so3, log_so3, make, skew

GRAVITY = np.array([0, 0, -9.81])


@dataclass
class Noise:
    """Densities as in calibration/imu.yaml: white noise per sqrt(Hz), and the random walk of the biases."""
    gyro: float = 2.26e-4                # rad/s/sqrt(Hz)
    acc: float = 1.10e-3                 # m/s^2/sqrt(Hz)
    gyro_walk: float = 8.25e-6           # rad/s^2/sqrt(Hz)
    acc_walk: float = 3.39e-5            # m/s^3/sqrt(Hz)


@dataclass
class State:
    R: np.ndarray
    v: np.ndarray
    p: np.ndarray
    bg: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ba: np.ndarray = field(default_factory=lambda: np.zeros(3))
    g: np.ndarray = field(default_factory=lambda: GRAVITY)

    def plus(self, e):
        """The state moved by an error of 18 numbers."""
        return State(self.R @ exp_so3(e[:3]), self.v + e[3:6], self.p + e[6:9], self.bg + e[9:12], self.ba + e[12:15], self.g + e[15:])

    def minus(self, other):
        """The error of 18 numbers that takes `other` to this state."""
        return np.r_[log_so3(other.R.T @ self.R), self.v - other.v, self.p - other.p, self.bg - other.bg, self.ba - other.ba, self.g - other.g]


@dataclass
class Summary:
    """What the IMU says about the motion between two times, whatever the state was at the first (Section 29.1)."""
    R: np.ndarray                        # rotation of the second IMU frame in the first
    v: np.ndarray                        # m/s, velocity gained in the first frame, gravity not yet removed
    p: np.ndarray                        # m, the same for position
    seconds: float
    C: np.ndarray                        # 9 x 9 covariance of the errors of (R, v, p)
    J: np.ndarray                        # 9 x 6, their change with the gyroscope and accelerometer bias


def steps(t, a, w, t0, t1):
    """The samples that cover t0 to t1: (start times, a, w, durations). Each sample holds until the next one, and the first
    and last are cut at t0 and t1."""
    first, stop = np.searchsorted(t, t0, "right") - 1, np.searchsorted(t, t1)
    if first < 0 or t1 > t[-1] + 0.01:
        raise ValueError(f"the IMU does not cover {t0:.3f} to {t1:.3f} s")
    edge = np.r_[t0, t[first + 1:stop], t1]
    return edge[:-1], a[first:stop], w[first:stop], np.diff(edge)


def right_jacobian(phi):
    """How Exp(phi) turns when phi changes: Exp(phi + d) = Exp(phi) Exp(Jr d) for small d."""
    angle, K = np.linalg.norm(phi), skew(phi)
    if angle < 1e-6:
        return np.eye(3) - K / 2
    return np.eye(3) - (1 - np.cos(angle)) / angle ** 2 * K + (angle - np.sin(angle)) / angle ** 3 * K @ K


def preintegrate(a, w, dt, bg=np.zeros(3), ba=np.zeros(3), noise=Noise()):
    """Sum the samples between two times into a Summary, with its covariance and bias Jacobians (Section 29.1)."""
    R, v, p, C, J = np.eye(3), np.zeros(3), np.zeros(3), np.zeros((9, 9)), np.zeros((9, 6))
    for a_k, w_k, h in zip(a, w, dt):
        f, turn = a_k - ba, (w_k - bg) * h
        F = np.eye(9); G = np.zeros((9, 6))                              # how old errors, and errors of this sample, arrive
        F[:3, :3] = exp_so3(turn).T
        F[3:6, :3] = -R @ skew(f) * h; F[6:9, :3] = -R @ skew(f) * h * h / 2; F[6:9, 3:6] = np.eye(3) * h
        G[:3, :3] = right_jacobian(turn) * h; G[3:6, 3:] = R * h; G[6:9, 3:] = R * h * h / 2
        C = F @ C @ F.T + G @ np.diag([noise.gyro ** 2 / h] * 3 + [noise.acc ** 2 / h] * 3) @ G.T
        J = F @ J - G                                                    # a bias is an error of every sample, with a minus sign
        p = p + v * h + R @ f * h * h / 2; v = v + R @ f * h; R = R @ exp_so3(turn)
    return Summary(R, v, p, float(np.sum(dt)), C, J)


def carry(x, s):
    """The 18 x 18 matrix that takes the errors at state x to the errors after the motion of the Summary s (Section 29.2)."""
    F, B = np.eye(18), np.eye(9)
    F[:3, :3] = s.R.T; F[3:6, :3] = -x.R @ skew(s.v); F[6:9, :3] = -x.R @ skew(s.p); F[6:9, 3:6] = np.eye(3) * s.seconds
    B[3:6, 3:6] = B[6:9, 6:9] = x.R                                      # the summary's v and p are in the first IMU frame
    F[:9, 9:15] = B @ s.J
    F[3:6, 15:] = np.eye(3) * s.seconds; F[6:9, 15:] = np.eye(3) * s.seconds ** 2 / 2
    return F


def predict(x, P, s, noise=Noise()):
    """The state and its covariance after the motion of a Summary made with the state's own biases (Section 29.2)."""
    T = s.seconds
    y = State(x.R @ s.R, x.v + x.g * T + x.R @ s.v, x.p + x.v * T + x.g * T * T / 2 + x.R @ s.p, x.bg, x.ba, x.g)
    F, B, Q = carry(x, s), np.eye(9), np.zeros((18, 18))
    B[3:6, 3:6] = B[6:9, 6:9] = x.R; Q[:9, :9] = B @ s.C @ B.T
    Q[9:15, 9:15] = np.diag([noise.gyro_walk ** 2 * T] * 3 + [noise.acc_walk ** 2 * T] * 3)
    return y, F @ P @ F.T + Q


def correct_with_pose(x, P, R, p, sd_turn, sd_place):
    """The state and covariance after somebody measured the pose (R, p) with the given standard deviations (rad, m):
    Chapter 26's update on the errors (Section 29.2)."""
    H = np.zeros((6, len(P))); H[:3, :3] = H[3:, 6:9] = np.eye(3)
    surprise = np.r_[log_so3(x.R.T @ R), p - x.p]
    e, P = update(np.zeros(len(P)), P, H, surprise, np.diag([sd_turn ** 2] * 3 + [sd_place ** 2] * 3))
    return x.plus(e), P


def register_with_prior(source, world, x, P, sigma=0.05, huber=0.1, iterations=30, hold=10, tolerance=1e-4):
    """Point-to-plane registration in which the predicted state x, with covariance P, is one more measurement
    (Section 29.3). `source` is in the IMU's frame. Returns the state, its covariance and the Fit of its pose."""
    y, prior, converged = x, np.linalg.inv(P), False
    for it in range(1, iterations + 1):
        if it <= hold:
            i, middle, N = world.planes(source @ y.R.T + y.p)
            if len(i) < 50:
                raise ValueError(f"only {len(i)} points of the sweep lie on a plane of the map")
        S = source[i]
        r = np.einsum("ij,ij->i", S @ y.R.T + y.p - middle, N)
        A = np.hstack([np.cross(S, N @ y.R), N])                         # rotation error on the right, position in the world
        w = np.minimum(1.0, huber / np.maximum(np.abs(r), 1e-12)) / sigma ** 2
        H, g, pose = prior.copy(), prior @ y.minus(x), [0, 1, 2, 6, 7, 8]
        H[np.ix_(pose, pose)] += A.T @ (w[:, None] * A); g[pose] += A.T @ (w * r)
        e = -np.linalg.solve(H, g); y = y.plus(e)
        if np.linalg.norm(e[pose]) < tolerance:
            converged = True; break
    T = np.eye(4); T[:3, :3] = y.R; T[:3, 3] = y.p
    size, axis = np.linalg.eigh(N.T @ N / len(N))
    S = source[i] @ y.R.T + y.p; r = np.einsum("ij,ij->i", S - middle, N)
    held, motions, centre, arm = observability(S, N)                     # the planes alone, without the prior
    return y, np.linalg.inv(H), Fit(T, float(np.sqrt(np.mean(r ** 2))), len(i) / len(source), float(size[0]), axis[:, 0], it, converged,
                                    float(held[0]), motions[:, 0], float(arm), centre)


def path(x, begin, a, w, dt):
    """Where the IMU is at the start of every sample and at the end of the last, integrated from state x; the other arguments
    are what `steps` returns (Section 29.4). Returns times (n,), R (n, 3, 3) and p (n, 3)."""
    R, v, p = x.R, x.v, x.p; Rs, ps = [R], [p]
    for a_k, w_k, h in zip(a, w, dt):
        f = R @ (a_k - x.ba) + x.g
        p = p + v * h + f * h * h / 2; v = v + f * h; R = R @ exp_so3((w_k - x.bg) * h)
        Rs.append(R); ps.append(p)
    return np.r_[begin, begin[-1] + dt[-1]], np.array(Rs), np.array(ps)


def deskew_along(P, t, t0, times, R, p):
    """Points measured at times t, moved into the frame the sensor had at t0, along a path of poses (Section 29.4)."""
    turn = Slerp(times, Rotation.from_matrix(R))
    where = lambda s: np.stack([np.interp(s, times, p[:, c]) for c in range(3)], 1)
    s = np.clip(t, times[0], times[-1])
    world = turn(s).apply(P) + where(s)
    return turn(t0).inv().apply(world - where([t0]))


def start(times, poses, imu, acc_bias=0.2):
    """State and covariance at times[0] from a second or two of odometry (Section 29.2). `poses` are of the IMU; their frame
    becomes the world. What the positions do beyond the integrated specific force is a parabola: its slope is the velocity, its
    curvature gravity. An accelerometer bias, up to about `acc_bias`, leans the gravity that is found; the covariance says so."""
    s = [preintegrate(*steps(*imu, times[0], t)[1:]) for t in times[1:]]; R, p = poses[0][:3, :3], poses[0][:3, 3]
    left = np.array([p] + [X[:3, 3] - R @ q.p for X, q in zip(poses[1:], s)])
    T = np.asarray(times) - times[0]
    (_, v, g), *_ = np.linalg.lstsq(np.stack([np.ones_like(T), T, T * T / 2], 1), left, rcond=None)
    x = State(R, v, p, g=g)
    P = np.diag(np.r_[[1e-4] * 3, [0.1] * 3, [1e-4] * 3, [0.01] * 3, [acc_bias] * 3, [0.05] * 3] ** 2)
    P[15:, 15:] += acc_bias ** 2 * np.eye(3)                             # the fit returned g - R b: what it lacks is R b,
    P[12:15, 15:] = acc_bias ** 2 * R.T; P[15:, 12:15] = P[12:15, 15:].T  # so the two errors go together
    H = np.zeros((1, 18)); H[0, 15:] = g / np.linalg.norm(g)             # but the size of gravity is known
    e, P = update(np.zeros(18), P, H, np.array([9.81 - np.linalg.norm(g)]), np.array([[0.01 ** 2]]))
    return x.plus(e), P


def made_up_walk(seconds, seed=0, sway=1.0, noise=Noise()):
    """A walk whose every state is known (Section 29.2): the IMU stream (t, a, w) at 400 Hz with noise and constant biases, and
    the true State at every tenth of a second. `sway` scales all rotation; 0 walks without turning."""
    rng = np.random.default_rng(seed); h = 1 / 400; t = np.arange(int(round(seconds * 400)) + 41) * h
    f, start_of = np.array([0.9, 1.1, 0.3]), rng.uniform(0, 2 * np.pi, (2, 3))
    w = sway * np.array([0.35, 0.3, 0.6]) * np.sin(2 * np.pi * f * t[:, None] + start_of[0])
    acc = np.array([1.0, 0.8, 2.0]) * np.sin(2 * np.pi * np.array([0.8, 1.0, 1.8]) * t[:, None] + start_of[1])
    bg, ba = rng.normal(0, 0.005, 3), rng.normal(0, 0.1, 3)
    x = State(exp_so3(np.r_[rng.normal(0, 0.1, 2), 0]), np.array([1.2, 0, 0]), np.zeros(3), bg, ba)
    truth, a = [], np.zeros_like(acc)
    for k in range(len(t)):
        if k % 40 == 0:
            truth.append(x)
        a[k] = x.R.T @ (acc[k] - GRAVITY)
        x = State(x.R @ exp_so3(w[k] * h), x.v + acc[k] * h, x.p + x.v * h + acc[k] * h * h / 2, bg, ba)
    size = 1 / np.sqrt(h)
    return ((t, a + ba + rng.normal(size=a.shape) * noise.acc * size, w + bg + rng.normal(size=w.shape) * noise.gyro * size),
            truth[:int(round(seconds * 10)) + 1])


class InertialOdometry:
    """Feed sweeps in order with step(); read .times, .states, .covariances, .fits and .poses (of the LiDAR). The world is
    the IMU's frame at the first sweep. The first `warm` sweeps are collected, then placed together (Chapter 29's build page).
    imu = (t, a, w) of the recording; T_imu_lidar takes LiDAR to IMU coordinates."""

    def __init__(self, imu, T_imu_lidar, cell=0.5, sigma=0.05, noise=Noise(), warm=15, enough=1500):
        self.imu, self.T, self.cell, self.sigma, self.noise, self.warm = imu, T_imu_lidar, cell, sigma, noise, warm
        self.map, self.waiting, self.enough = LocalMap(), [], enough
        self.times, self.states, self.covariances, self.fits = [], [], [], []

    @property
    def poses(self):
        return [make(x.R, x.p) @ self.T for x in self.states]

    def level(self):
        """The rotation that turns the world so that z points up, by the present estimate of gravity."""
        g = self.states[-1].g
        return Rotation.align_vectors([[0, 0, -1.0]], [g / np.linalg.norm(g)])[0].as_matrix()

    def step(self, P, t):
        P = transform(self.T, P)                                         # from here on everything is in the IMU's frame
        if self.states:
            self.follow(P, t)
        else:
            self.waiting.append((P, t))
            if len(self.waiting) == self.warm:
                self.begin()

    def follow(self, P, t):
        """Forecast, de-skew, register with the forecast, remember."""
        t0, before, x = float(np.median(t)), self.times[-1], self.states[-1]
        s = preintegrate(*steps(*self.imu, before, t0)[1:], x.bg, x.ba, self.noise)
        ahead, C = predict(x, self.covariances[-1], s, self.noise)
        Q = deskew_along(P, t, t0, *path(x, *steps(*self.imu, before, float(t.max()))))
        Q = Q[first_per_cell(Q, self.cell)]
        x, C, fit = register_with_prior(spread(Q, self.enough), self.map, ahead, C, self.sigma)
        self.fits.append(fit); self.remember(t0, x, C, Q)

    def remember(self, t0, x, C, Q):
        self.map.add(Q @ x.R.T + x.p, x.p)
        self.times.append(t0); self.states.append(x); self.covariances.append(C)

    def begin(self):
        """Chapter 28's odometry with the gyroscope's turn gives poses; start() turns them into a state; then the waiting
        sweeps are placed properly."""
        o = Odometry(self.cell, passes=1)
        for P, t in self.waiting:
            t0 = float(np.median(t))
            o.step(P, t, preintegrate(*steps(*self.imu, o.times[-1], t0)[1:]).R if o.times else None)
        x, C = start(o.times, o.poses, self.imu)
        P, t = self.waiting[0]; t0 = o.times[0]
        Q = deskew(P, t, t0, twist_between(o.poses[0], o.poses[1], o.times[1] - t0))
        self.remember(t0, x, C, Q[first_per_cell(Q, self.cell)])
        for P, t in self.waiting[1:]:
            self.follow(P, t)
        self.waiting = []
