"""recon3d.deskew (Chapter 14): known answers, the lab's functions, and faults that the checks must refuse."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from labs.ch14 import deskew as lab
from recon3d import deskew as D, spires as SP


def wall_sweep(axis=(0, 0, 1), rate=np.radians(45), n=2000):
    """A wall 10 m ahead seen from a base that walks at 1.2 m/s and turns at a constant rate about `axis`."""
    ts = np.arange(0, 1.0001, 0.05); T = np.tile(np.eye(4), (len(ts), 1, 1))
    turn = lambda t: Rotation.from_rotvec(np.outer(t, rate * np.array(axis) / np.linalg.norm(axis)))
    T[:, :3, :3] = turn(ts).as_matrix(); T[:, 0, 3] = 1.2 * ts
    g = np.random.default_rng(14); t = g.uniform(0.4, 0.5, n)
    wall = np.c_[np.full(n, 10.0), g.uniform(-5, 5, n), g.uniform(-1, 1, n)]
    base = turn(t).inv().apply(wall - np.c_[1.2 * t, 0 * t, 0 * t])                    # closed form, without SP.interp
    M = SP.T_BASE_LIDAR; return ts, T, (base - M[:3, 3]) @ M[:3, :3], t, wall


@pytest.mark.parametrize("axis", [(0, 0, 1), (0.3, -0.5, 0.8)])
def test_a_pose_each_recovers_the_wall_and_so_does_constant_velocity(axis):
    ts, T, p, t, wall = wall_sweep(axis)
    assert np.abs(D.place(p, SP.interp(ts, T, t)) - wall).max() < 1e-9
    assert np.abs(D.place(p, D.constant_velocity(ts, T, t)) - wall).max() < 1e-9
    one = np.linalg.norm(D.place(p, SP.interp(ts, T, [np.median(t)])[0]) - wall, axis=1).max()
    assert 0.2 < one < 0.052 * (1.2 + np.radians(45) * 11.4)


def test_planted_faults_are_noticed():
    ts, T, p, t, wall = wall_sweep((0.3, -0.5, 0.8)); G = SP.interp(ts, T, t); M = SP.T_BASE_LIDAR
    H = G @ M; transposed = np.einsum("nji,nj->ni", H[:, :3, :3], p) + H[:, :3, 3]
    for bad in (transposed, D.place(p, M @ G, mount=np.eye(4)), D.place(p, SP.interp(ts, T, t + 0.05))):
        assert np.abs(bad - wall).max() > 0.1


def test_displacement_by_hand_and_to_first_order():
    points = np.array([[0, 2.0, 0], [0, -2.0, 0], [2.0, 0, 0]]); late = np.full(3, 0.1)
    e = D.displacement(points, late, np.array([2.0, 0, 0]), np.array([0, 0, 1.0]), mount=np.eye(4))
    assert np.allclose(e, [[0, 0, 0], [0.4, 0, 0], [0.2, 0.2, 0]])
    ts, T, p, t, wall = wall_sweep(); s = np.median(t); base = SP.interp(ts, T, [s])[0]
    v, w = D.mean_rates(ts, T, t.min(), t.max()); assert np.allclose(w, [0, 0, np.radians(45)]) and np.isclose(np.linalg.norm(v), 1.2, rtol=1e-3)
    measured = (D.place(p, base) - wall) @ base[:3, :3]; miss = np.linalg.norm(measured - D.displacement(p, s - t, v, w), axis=1)
    assert miss.max() < 0.02 and miss.max() < 0.05 * np.linalg.norm(measured, axis=1).max()    # what is left is second order


def test_bins_by_hand():
    assert np.allclose(D.bin_centres(np.array([0.0, 0.1, 0.25, 0.6, 1.0]), 4), [0.125, 0.125, 0.375, 0.625, 0.875])


def test_methods_agree_with_the_lab():
    ts, T, p, t, _ = wall_sweep((0.3, -0.5, 0.8))
    for name, G in (("single", SP.interp(ts, T, [np.median(t)])[0]), ("bins5", SP.interp(ts, T, D.bin_centres(t, 5))),
                    ("cv", D.constant_velocity(ts, T, t)), ("point", SP.interp(ts, T, t))):
        assert np.abs(D.place(p, G) - lab.world(p, t, ts, T, name)).max() < 1e-12


def test_returns_drops_copies_and_the_range_limits():
    a = np.zeros(5, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("timestamp", "f8"), ("ring", "u2")])
    a["x"] = [0.5, 10, 10, 70, np.nan]; a["ring"] = [0, 1, 1, 2, 3]; a["timestamp"] = [0, 0.01, 0.0101, 0.02, 0.03]
    p, t, r = D.returns(a)
    assert p.shape == (1, 3) and r.tolist() == [10.0] and p.dtype == np.float64


def swinging(t, axis, f=7.0, size=np.radians(2)):
    """A rig that swings about `axis`: its orientation and its rate in its own axes."""
    a = np.array(axis, float) / np.linalg.norm(axis)
    return Rotation.from_rotvec(np.outer(size * np.sin(2 * np.pi * f * t), a)), np.outer(size * 2 * np.pi * f * np.cos(2 * np.pi * f * t), a)


def test_gyroscope_fills_in_what_slerp_cannot_despite_a_bias():
    ts = np.arange(0, 2, 0.05); T = np.tile(np.eye(4), (len(ts), 1, 1)); T[:, :3, :3] = swinging(ts, (0.2, 1, 0.4))[0].as_matrix()
    tg = np.arange(0, 2, 0.0025); A = SP.T_BASE_IMU[:3, :3]                                # rates as the IMU sees them
    turned = D.integrate(tg, swinging(tg, (0.2, 1, 0.4))[1] @ A + np.radians(0.5))
    ask = np.linspace(0.1, 1.9, 1000); truth = swinging(ask, (0.2, 1, 0.4))[0]
    off = lambda G: np.degrees((truth.inv() * Rotation.from_matrix(G[:, :3, :3])).magnitude()).max()
    assert off(SP.interp(ts, T, ask)) > 0.5 and off(D.gyro_poses(ts, T, turned, ask)) < 0.02
    assert off(D.gyro_poses(ts, T, turned, ask, imu=np.eye(4))) > 0.5                      # the wrong axes are no better than slerp


def test_gyro_poses_pass_through_the_trajectory_and_reduce_to_slerp():
    ts = np.arange(0, 2, 0.05); T = np.tile(np.eye(4), (len(ts), 1, 1)); T[:, :3, :3] = swinging(ts, (0.2, 1, 0.4))[0].as_matrix()
    tg = np.arange(-0.01, 2.01, 0.0025); g = np.random.default_rng(0)
    assert np.abs(D.gyro_poses(ts, T, D.integrate(tg, g.normal(0, 1, (len(tg), 3))), ts)[:, :3, :3] - T[:, :3, :3]).max() < 1e-9
    ask = np.linspace(0.1, 1.9, 200); still = D.integrate(tg, np.zeros((len(tg), 3)))
    assert np.abs(D.gyro_poses(ts, T, still, ask) - SP.interp(ts, T, ask)).max() < 1e-9
    late = D.integrate(tg[tg > 1], np.zeros(((tg > 1).sum(), 3)))                          # no gyroscope, no pose
    assert np.isnan(D.gyro_poses(ts, T, late, np.array([0.5]))).all()


def test_slots_find_the_firing_and_the_phase_of_each_ring():
    g = np.random.default_rng(6); ring = np.repeat(np.arange(64), 50); k = g.integers(0, 600, len(ring))
    phase = g.uniform(-0.25, 0.25, 64); az = np.radians(0.6 * k + phase[ring] + g.normal(0, 0.01, len(ring)))
    p = np.c_[np.cos(az), np.sin(az), 0 * az] * g.uniform(1, 50, (len(ring), 1))
    found, turned = D.slots(p, ring)
    assert np.array_equal(found, k) and np.abs(turned - phase).max() < 0.01
