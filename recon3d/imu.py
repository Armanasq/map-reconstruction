"""What an inertial sensor reads, how noisy it is, and what happens when its readings are added up. Written in Chapter 8.

Times are in seconds, specific force in m/s^2 and angular rate in rad/s, both along the sensor's own axes. The world's z points
up. Chapter 29's recon3d/inertial.py goes on from here with covariances and an estimator.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

G = 9.81


def perfect_readings(t, R, p, step, g=G):
    """What an ideal IMU would read on a path sampled every `step` seconds.

    R (n, 3, 3): sensor to world, p (n, 3): its position. Returns the force at the samples 1 .. n - 2 and the rate halfway
    between samples: (t[1:-1], force), (t[:-1] + step / 2, rate)."""
    a = (p[2:] - 2 * p[1:-1] + p[:-2]) / step ** 2
    force = np.einsum("nji,nj->ni", R[1:-1], a + [0, 0, g])
    turn = np.einsum("nji,njk->nik", R[:-1], R[1:])
    return (t[1:-1], force), (t[:-1] + step / 2, Rotation.from_matrix(turn).as_rotvec() / step)


def spectrum(x, rate, length=4096):
    """Power per Hz of each column of x (n, c), split over positive and negative frequencies: (f, S).

    Pieces of `length` samples with half overlap, a Hann window, and the median over the pieces, corrected to the mean."""
    w = np.hanning(length)
    piece = np.stack([x[i:i + length] for i in range(0, len(x) - length + 1, length // 2)])
    piece = (piece - piece.mean(1, keepdims=True)) * w[:, None]
    S = np.abs(np.fft.rfft(piece, axis=1)) ** 2 / (rate * np.sum(w ** 2))
    return np.fft.rfftfreq(length, 1 / rate), np.median(S, axis=0) / np.log(2)


def allan(x, rate, sizes):
    """Allan deviation of the columns of x (n, c) for windows of m samples, m in sizes: (window lengths in s, deviations)."""
    total = np.vstack([np.zeros(x.shape[1]), np.cumsum(x, axis=0)])
    out = []
    for m in sizes:
        mean = (total[m:] - total[:-m]) / m                # of every window of m samples
        step = mean[m:] - mean[:-m]                        # from one window to the next one
        out.append(np.sqrt(np.mean(step ** 2, axis=0) / 2))
    return np.asarray(sizes) / rate, np.array(out)


def noise_to_position(t, gyro, acc, g=G):
    """Horizontal position error after t seconds from white noise of the two densities, one axis (Section 8.3)."""
    return np.sqrt(acc ** 2 * t ** 3 / 3 + (g * gyro) ** 2 * t ** 5 / 20)


def add_up(R, v, p, acc, rate, dt, g=G):
    """Integrate many starts at once. R (m, 3, 3), v and p (m, 3) at the start; acc and rate (n, m, 3), n samples each of
    length dt (n,) or (n, m). Returns R, v (m, 3) at the end and the positions (n, m, 3) after every sample."""
    R, v, p = R.copy(), v.copy(), p.copy()
    dt = np.broadcast_to(np.asarray(dt)[..., None], acc.shape[:2]) if np.ndim(dt) < 2 else dt
    path = np.empty_like(acc)
    for k in range(len(acc)):
        h = dt[k][:, None]
        a = np.einsum("mij,mj->mi", R, acc[k]) - [0, 0, g]
        p += v * h + 0.5 * a * h * h
        v += a * h
        R = R @ Rotation.from_rotvec(rate[k] * h).as_matrix()
        path[k] = p
    return R, v, path


def start_velocity(R, p, p_end, acc, rate, dt, g=G):
    """The velocity at the END of a window of samples, from the pose at its start and the position at its end."""
    zero = np.zeros_like(p)
    _, gained, path = add_up(R, zero, zero, acc, rate, dt, g)
    seconds = np.sum(np.broadcast_to(np.asarray(dt)[..., None], acc.shape[:2]) if np.ndim(dt) < 2 else dt, axis=0)
    return (p_end - p - path[-1]) / seconds[:, None] + gained


def smooth_at(t, x, seconds, at):
    """The columns of x (n, c), smoothed by a Gaussian of that many seconds, read at the times `at`."""
    y = gaussian_filter1d(x, seconds / np.median(np.diff(t)), axis=0)
    return np.stack([np.interp(at, t, y[:, c]) for c in range(x.shape[1])], 1)


def block_error(x, blocks):
    """Standard error of the mean of x (n, ...) from the spread of the means of consecutive blocks."""
    m = np.array([b.mean(axis=0) for b in np.array_split(x, blocks)])
    return m.std(axis=0, ddof=1) / np.sqrt(blocks)


def rotation_between(a, b):
    """The rotation X with a = X b in the least-squares sense, for turns a, b (n, 3) of two sensors on one rig (Section 9.1)."""
    U, _, Vt = np.linalg.svd(a.T @ b)
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def small_changes(a, b, db):
    """Least squares for a = Exp(e) b + late * db + c, all small: rows (e, late, c), 7 numbers (Section 9.2).

    a, b (n, 3): turns or rates of two sensors in the SAME axes; db (n, 3): how b changes per second of delay."""
    n = len(a)
    J = np.zeros((n, 3, 7))
    J[:, 0, 1], J[:, 0, 2], J[:, 1, 0], J[:, 1, 2], J[:, 2, 0], J[:, 2, 1] = b[:, 2], -b[:, 1], -b[:, 2], b[:, 0], b[:, 1], -b[:, 0]
    J[:, :, 3] = db
    J[:, [0, 1, 2], [4, 5, 6]] = 1
    return np.linalg.lstsq(J.reshape(-1, 7), (a - b).ravel(), rcond=None)[0]
