import numpy as np
from labs.ch08.fix_velocity import G, velocity_from_window


def test_velocity_from_window_constant_acceleration():
    """V0: a level, non-rotating IMU on p(t) = p0 + v0 t + a t^2 / 2; the estimator returns v at the window's end."""
    t = np.arange(0, 1.0 + 1e-9, 1 / 400); p0, v0, a = np.array([1.0, 2, 3]), np.array([0.8, -0.3, 0.1]), np.array([0.2, 0.1, -0.05])
    acc = np.tile(a + [0, 0, G], (len(t), 1)); gyr = np.zeros((len(t), 3))
    kb = len(t) - 1; p_b = p0 + v0 * t[kb] + 0.5 * a * t[kb] ** 2
    v = velocity_from_window(t, acc, gyr, 0, kb, np.eye(3), p0, p_b, np.zeros(3), np.zeros(3))
    assert np.abs(v - (v0 + a * t[kb])).max() < 1e-6
