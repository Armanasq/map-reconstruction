import gtsam
import numpy as np
from scipy.spatial.transform import Rotation

from labs.ch29 import lio as L


def test_samples_cut_the_interval_at_both_ends():
    t = np.arange(0, 1.0, 0.0025); a = np.zeros((len(t), 3)); w = np.zeros((len(t), 3))
    tt, aa, ww, dt = L.samples(t, a, w, 0.1001, 0.2003)
    assert np.isclose(tt[0], 0.1001) and np.isclose(dt.sum(), 0.1002) and np.all(dt > 0)


def test_samples_skip_repeated_time_stamps():
    t = np.array([0.0, 0.01, 0.01, 0.02, 0.03]); z = np.zeros((5, 3))
    _, _, _, dt = L.samples(t, z, z, 0.0, 0.03)
    assert np.all(dt > 0) and np.isclose(dt.sum(), 0.03)


def test_own_preintegration_at_rest_gives_gravity_times_time():
    n, d = 40, 0.0025; acc = np.tile([0, 0, 9.81], (n, 1)); gyr = np.zeros((n, 3))
    R, v, p = L.own_preintegration(acc, gyr, np.full(n, d))
    assert np.allclose(R, np.eye(3)) and np.allclose(v, [0, 0, 9.81 * n * d]) and np.allclose(p, [0, 0, 0.5 * 9.81 * (n * d) ** 2])


def test_own_preintegration_equals_gtsam():
    g = np.random.default_rng(29); n = 40; dt = np.full(n, 0.0025)
    acc = g.normal([0, 0, 9.81], 1.0, (n, 3)); gyr = g.normal(0, 0.5, (n, 3))
    R, v, p = L.own_preintegration(acc, gyr, dt)
    pim = gtsam.PreintegratedCombinedMeasurements(gtsam.PreintegrationCombinedParams.MakeSharedU(9.81), gtsam.imuBias.ConstantBias())
    for a_, w_, d in zip(acc, gyr, dt):
        pim.integrateMeasurement(a_, w_, d)
    rel = lambda x, y: np.linalg.norm(x - y) / np.linalg.norm(y)                   # check L2's criterion: 1e-6 relative
    assert rel(R, pim.deltaRij().matrix()) <= 1e-6 and rel(v, pim.deltaVij()) <= 1e-6 and rel(p, pim.deltaPij()) <= 1e-6


def test_deskew_imu_with_constant_poses_is_the_identity():
    ts = np.array([0.0, 0.1]); Ts = np.tile(np.eye(4), (2, 1, 1)); p = np.random.default_rng(1).normal(size=(20, 3))
    assert np.allclose(L.deskew_imu(p, np.linspace(0, 0.1, 20), 0.05, ts, Ts), p, atol=1e-12)


def test_deskew_imu_undoes_a_known_translation():
    ts = np.array([0.0, 0.1]); Ts = np.tile(np.eye(4), (2, 1, 1)); Ts[1, 0, 3] = 0.12
    q = L.deskew_imu(np.array([[5.0, 0, 0]]), np.array([0.1]), 0.0, ts, Ts)
    assert np.allclose(q[0], [5.12, 0, 0], atol=1e-12)
