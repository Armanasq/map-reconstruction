"""Tests for recon3d.imu (Chapter 8): hand cases, laws with a closed form, and agreement with GTSAM and SciPy."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scipy.spatial.transform import Rotation                            # noqa: E402
from recon3d import imu                                              # noqa: E402

RATE = 400.0


def test_a_sensor_at_rest_reads_g_upwards():
    n = 50; t = np.arange(n) * 0.05
    tilt = np.array([[1, 0, 0], [0, 0, -1.0], [0, 1, 0]])              # the sensor's y axis points up
    (_, f), (_, w) = imu.perfect_readings(t, np.tile(tilt, (n, 1, 1)), np.zeros((n, 3)), 0.05)
    assert np.allclose(f, [0, imu.G, 0]) and np.allclose(w, 0)


def test_a_turntable():
    """2 m from the axis at 0.5 rad/s: 0.5 m/s^2 towards the axis, 0.5 rad/s about z."""
    step = 1e-3; t = np.arange(400) * step; a = 0.5 * t; z = 0 * a
    R = np.stack([np.stack([np.cos(a), -np.sin(a), z], 1), np.stack([np.sin(a), np.cos(a), z], 1), np.tile([0, 0, 1.0], (400, 1))], 1)
    p = 2 * R[:, :, 0]
    (_, f), (_, w) = imu.perfect_readings(t, R, p, step)
    assert np.allclose(f, [-0.5, 0, imu.G], atol=1e-6) and np.allclose(w, [0, 0, 0.5], atol=1e-9)


def test_spectrum_of_white_noise_and_against_scipy():
    from scipy.signal import welch
    x = np.random.default_rng(0).normal(0, 0.02 * np.sqrt(RATE), (400_000, 2))      # density 0.02
    f, S = imu.spectrum(x, RATE)
    assert np.allclose(np.sqrt(np.median(S[10:-10], axis=0)), 0.02, rtol=0.02)
    g, P = welch(x, fs=RATE, window=np.hanning(4096), nperseg=4096, axis=0, average="median")
    assert np.allclose(S[1:-1], P[1:-1] / 2, rtol=0.01)                              # SciPy: positive frequencies only


def test_allan_of_white_noise_and_of_a_walk():
    rng = np.random.default_rng(1); m = [40, 400, 4000]
    tau, d = imu.allan(rng.normal(0, 0.01 * np.sqrt(RATE), (400_000, 3)), RATE, m)
    assert np.allclose(d.mean(axis=1), 0.01 / np.sqrt(tau), rtol=0.06)
    walk = np.cumsum(rng.normal(0, 0.003 / np.sqrt(RATE), (400_000, 8)), axis=0)
    tau, d = imu.allan(walk, RATE, m)
    assert np.allclose(np.sqrt((d ** 2).mean(axis=1)), 0.003 * np.sqrt(tau / 3), rtol=0.12)


def rest(m, n):
    return np.tile(np.eye(3), (m, 1, 1)), np.zeros((m, 3)), np.zeros((m, 3)), np.tile([0, 0, imu.G], (n, m, 1)), np.zeros((n, m, 3))


def test_known_paths():
    R, v, p, f, w = rest(3, 800)
    f = f + np.array([[0, 0, 0], [0.5, 0, 0], [0, 0, 0]]); w = w + np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0.3]])
    R1, v1, path = imu.add_up(R, v, p, f, w, np.full(800, 1 / RATE))
    assert np.allclose(path[-1], [[0, 0, 0], [1, 0, 0], [0, 0, 0]], atol=1e-12) and np.allclose(v1[1], [1, 0, 0])
    assert np.isclose(np.arctan2(R1[2, 1, 0], R1[2, 0, 0]), 0.6)


def test_against_the_estimator_of_chapter_29():
    from recon3d.inertial import State, path
    rng = np.random.default_rng(2); n = 300
    f = np.array([0.2, -0.1, imu.G]) + rng.normal(0, 0.5, (n, 1, 3)); w = rng.normal(0, 1, (n, 1, 3)); h = rng.uniform(0.002, 0.003, n)
    R, _, mine = imu.add_up(np.eye(3)[None], np.array([[1.0, 0, 0]]), np.zeros((1, 3)), f, w, h)
    _, Rs, ps = path(State(np.eye(3), np.array([1.0, 0, 0]), np.zeros(3)), np.r_[0, np.cumsum(h)[:-1]], f[:, 0], w[:, 0], h)
    assert np.allclose(mine[:, 0], ps[1:], atol=1e-10) and np.allclose(R[0], Rs[-1], atol=1e-10)


def test_start_velocity_on_a_constant_acceleration():
    R, _, p, f, w = rest(1, 400); a, v0 = np.array([0.3, -0.2, 0.05]), np.array([1.1, 0.4, 0])
    v = imu.start_velocity(R, p, p + v0 + a / 2, f + a, w, np.full(400, 1 / RATE))
    assert np.allclose(v, v0 + a, atol=1e-9)


def test_noise_law_against_simulation():
    m, n = 400, 2000; rng = np.random.default_rng(3); gyro, acc = 2e-4, 1e-3
    R, v, p, f, w = rest(m, n)
    _, _, path = imu.add_up(R, v, p, f + rng.normal(0, acc * np.sqrt(RATE), f.shape), w + rng.normal(0, gyro * np.sqrt(RATE), w.shape), np.full(n, 1 / RATE))
    assert np.isclose(path[-1, :, :2].std(), imu.noise_to_position(5.0, gyro, acc), rtol=0.1)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test(); print("ok", name)


def test_rotation_between_two_sensors():
    """Turns of one body seen in two sets of axes give the rotation between the axes, a proper one even for a flat set."""
    rng = np.random.default_rng(4)
    X = Rotation.from_rotvec([0.3, -1.2, 0.8]).as_matrix()
    b = rng.normal(size=(50, 3))
    assert np.allclose(imu.rotation_between(b @ X.T, b), X, atol=1e-12)
    flat = b * [1, 1, 0]                                   # two axes of turning are enough
    assert np.allclose(imu.rotation_between(flat @ X.T, flat), X, atol=1e-12)


def test_small_changes_finds_planted_ones():
    """A delay of 3 ms, a turn of a milliradian and a constant, planted in a signal whose derivative is known."""
    t = np.linspace(0, 60, 4000)
    f, phase = np.array([1.1, 1.7, 0.6]), np.array([0.0, 1.0, 2.0])
    b, db = np.sin(t[:, None] * f + phase), f * np.cos(t[:, None] * f + phase)
    e, late, c = np.array([1e-3, -2e-3, 0.5e-3]), 0.003, np.array([0.01, 0.02, -0.03])
    got = imu.small_changes(b + np.cross(e, b) + late * db + c, b, db)
    assert np.allclose(got, np.r_[e, late, c], atol=1e-12)
