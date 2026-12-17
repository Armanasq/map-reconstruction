import numpy as np
from scipy.spatial.transform import Rotation

from labs.ch28 import odom as O


def test_exp_log_round_trip():
    x = np.array([0.1, -0.2, 0.05, 1.0, 2.0, -0.5])
    assert np.allclose(O.log6(O.exp6(x)), x, atol=1e-12)


def test_deskew_with_no_twist_is_the_identity():
    p = np.random.default_rng(0).normal(size=(100, 3)); tau = np.linspace(0, 0.1, 100)
    assert np.array_equal(O.deskew(p, tau, 0.05, None), p)
    assert np.allclose(O.deskew(p, tau, 0.05, np.zeros(6)), p)


def test_deskew_moves_a_point_by_the_twist_times_dt():
    xi = np.array([0, 0, np.radians(20), 1.0, 0, 0]); p = np.array([[5.0, 0, 0]])
    q = O.deskew(p, np.array([0.1]), 0.0, xi)
    R = Rotation.from_rotvec([0, 0, np.radians(2)]).as_matrix()
    assert np.allclose(q[0], R @ p[0] + [0.1, 0, 0], atol=1e-12)


def test_umeyama_recovers_a_rigid_motion():
    g = np.random.default_rng(1); b = g.normal(size=(50, 3)); R = Rotation.from_rotvec([0.2, -0.1, 0.3]).as_matrix(); t = np.array([1.0, -2.0, 0.5])
    R2, t2 = O.umeyama(b @ R.T + t, b)
    assert np.allclose(R2, R, atol=1e-12) and np.allclose(t2, t, atol=1e-12)


def test_map_caps_points_per_voxel_and_drops_far_points():
    M = O.Map(); p = np.full((50, 3), 0.5); M.add(p, np.zeros(3))
    assert len(M.pts) == O.MAXPTS
    M.add(np.array([[200.0, 0, 0]]), np.zeros(3))
    assert len(M.pts) == O.MAXPTS
