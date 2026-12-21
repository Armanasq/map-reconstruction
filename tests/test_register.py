"""recon3d/register.py against facts that do not depend on any program (Chapter 27, build page, Step 2)."""
import numpy as np

from recon3d.cloud import thin
from recon3d.register import difference, exp, icp, kabsch, transform


def room(n=6000, seed=0):
    """Points on the floor and three walls of a 10 x 8 x 3 m room, sensor inside it at the origin."""
    g = np.random.default_rng(seed); u, k = g.random((n, 2)), g.integers(0, 4, n)
    faces = [np.c_[10 * u[:, 0], 8 * u[:, 1], 0 * u[:, 0]], np.c_[0 * u[:, 0], 8 * u[:, 0], 3 * u[:, 1]],
             np.c_[10 * u[:, 0], 0 * u[:, 0], 3 * u[:, 1]], np.c_[10 * u[:, 0], 8 + 0 * u[:, 0], 3 * u[:, 1]]]
    return np.choose(k[:, None], faces) - [5, 4, 1]

move = exp(np.r_[np.radians(3) * np.array([.3, .2, .93]) / np.linalg.norm([.3, .2, .93]), .24, -.15, .1])     # 0.3 m, 3 deg


def test_recovers_a_known_motion():
    rng = np.random.default_rng(27); P = room()
    moved_back = transform(np.linalg.inv(move), P)                                                          
    f = icp(moved_back + rng.normal(0, .01, P.shape), P + rng.normal(0, .01, P.shape))
    metres, degrees = difference(move, f.T)
    assert f.converged and metres < 0.005 and degrees < 0.05, (metres, degrees)


def test_flat_ground_reports_that_it_can_slide():
    P = room(); ground = P[P[:, 2] < -0.99]
    N = np.tile([0.0, 0.0, 1.0], (len(ground), 1)) + np.random.default_rng(1).normal(0, 1e-3, (len(ground), 3)) 
    f = icp(ground, ground, target_normals=N / np.linalg.norm(N, axis=1, keepdims=True))
    assert f.weakest < 1e-3 and abs(f.direction[2]) < 0.05, (f.weakest, f.direction)


def test_refuses_a_guess_that_matches_nothing():
    far = np.eye(4); far[0, 3] = 100.0
    try:
        icp(room(), room(), far)
    except ValueError as e:
        assert "too far off" in str(e); return
    raise AssertionError("returned a pose from nothing")


def test_kabsch_hand_example():
    P = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0.]]); Q = np.array([[1, 1, 0], [1, 3, 0], [0, 1, 0.]])
    assert np.allclose(kabsch(P, Q), [[0, -1, 0, 1], [1, 0, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]])


def test_kabsch_never_returns_a_mirror_image():
    for seed in range(200):
        g = np.random.default_rng(seed); P = np.c_[g.uniform(0, 2, (20, 2)), g.normal(0, .01, 20)]
        assert np.linalg.det(kabsch(P, P + g.normal(0, .05, P.shape))[:3, :3]) > 0


def test_thin_returns_cell_means():
    P = np.array([[0.05, 0.05, 0.05], [0.15, 0.05, 0.05], [0.25, 0.05, 0.05]])
    assert np.allclose(np.sort(thin(P)[:, 0]), [0.10, 0.25])
