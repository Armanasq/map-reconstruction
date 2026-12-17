import numpy as np
from scipy.spatial.transform import Rotation

from labs.ch27 import register as R


def room(n=20000, seed=0):
    """Points on the floor and three walls of a 10 x 8 x 3 m room: no direction is unconstrained."""
    g = np.random.default_rng(seed); u = g.random((n, 2)); k = g.integers(0, 4, n); p = np.zeros((n, 3))
    p[k == 0] = np.c_[10 * u[k == 0, 0], 8 * u[k == 0, 1], np.zeros((k == 0).sum())]
    p[k == 1] = np.c_[np.zeros((k == 1).sum()), 8 * u[k == 1, 0], 3 * u[k == 1, 1]]
    p[k == 2] = np.c_[10 * u[k == 2, 0], np.zeros((k == 2).sum()), 3 * u[k == 2, 1]]
    p[k == 3] = np.c_[10 * u[k == 3, 0], 8 * np.ones((k == 3).sum()), 3 * u[k == 3, 1]]
    return p - [5, 4, 1]


def moved():
    T = np.eye(4); T[:3, :3] = Rotation.from_rotvec([0, 0, np.radians(2)]).as_matrix(); T[:3, 3] = [0.15, -0.1, 0.05]
    return T


def test_err_of_a_known_transform():
    T = moved(); t, r = R.err(np.eye(4), T)
    assert abs(t - np.linalg.norm([0.15, -0.1, 0.05])) < 1e-12 and abs(r - 2) < 1e-9


def test_perturbation_has_the_requested_size():
    g = np.random.default_rng(1)
    for lev in (0.25, 4.0):
        assert abs(np.linalg.norm(R.perturb(g, "t", lev)[:3, 3]) - lev) < 1e-12
    for lev in (5.0, 90.0):
        assert abs(R.err(np.eye(4), R.perturb(g, "r", lev))[1] - lev) < 1e-9


def test_ndt_recovers_a_known_transform():
    p = room() + [0.37, 0.21, 0.43]; T = moved(); src = (p - T[:3, 3]) @ T[:3, :3]   # src = T^-1 p
    est = R.NDT(p).align(src, np.eye(4)); t, r = R.err(T, est)
    assert t < 0.01 and r < 0.1


def test_ndt_fails_when_planes_lie_on_cell_boundaries():
    """A plane exactly on a cell face: a small move drops half its points into empty cells (Section 27.4)."""
    p = room(); T = moved(); src = (p - T[:3, 3]) @ T[:3, :3]
    assert R.err(T, R.NDT(p).align(src, np.eye(4)))[0] > 0.05


def test_ndt_constants_match_magnusson():
    n = R.NDT(room())                                                      # d1 < 0 < d2 for a 0.55 outlier ratio
    assert n.d1 < 0 < n.d2


def test_point_to_plane_recovers_a_known_transform():
    p = room(); T = moved(); src = (p - T[:3, 3]) @ T[:3, :3]
    S, Tt = R.cloud(src, 0.1), R.cloud(p, 0.1); t, r = R.err(T, R.local("p2l", S, Tt, np.eye(4)))
    assert t < 0.01 and r < 0.1
