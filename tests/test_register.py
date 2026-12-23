"""recon3d/register.py against facts that do not depend on any program (Chapter 27, build page, Step 2)."""
import numpy as np

import pytest

from recon3d.cloud import thin
from recon3d.coarse import draws_needed, ransac
from recon3d.register import Fit, covariance, difference, exp, icp, kabsch, observability, observable_step, plane_system, transform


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


def test_kabsch_refuses_points_on_one_line():
    """Fifty points or two: a turn about their common line changes nothing. Before 22 December only the count was checked."""
    g = np.random.default_rng(0); line = g.normal(size=(50, 1)) * [[1.0, 2.0, 0.5]]
    for noise in (0, 0.01):
        with pytest.raises(ValueError, match="one line"):
            kabsch(line, transform(move, line) + g.normal(0, noise, line.shape))
    with pytest.raises(ValueError):
        kabsch(np.ones((5, 3)), np.ones((5, 3)))
    for seed in range(20):                                                       # whatever the turn, nothing is left over and
        there = exp(np.random.default_rng(seed).normal(size=6))                  # the answer is a rotation, not a mirror image
        T = kabsch(line, transform(there, line), any_turn=True)
        assert np.allclose(transform(T, line), transform(there, line)) and np.isclose(np.linalg.det(T[:3, :3]), 1)
    flat = np.c_[g.normal(size=(50, 2)), np.zeros(50)]; assert np.allclose(kabsch(flat, transform(move, flat)), move)


def round_room(n, seed, radius=5.0):
    """Points on the wall and floor of a round room 4 m high, 1 cm of noise. Turning about its axis changes nothing."""
    g = np.random.default_rng(seed); m = int(0.75 * n); a, b = g.uniform(0, 2 * np.pi, m), g.uniform(0, 2 * np.pi, n - m); r = radius * np.sqrt(g.random(n - m))
    return np.r_[np.c_[radius * np.cos(a), radius * np.sin(a), g.uniform(-1.5, 2.5, m)], np.c_[r * np.cos(b), r * np.sin(b), np.full(n - m, -1.5)]] + g.normal(0, 0.01, (n, 3))


def test_round_room_reports_that_it_can_turn():
    """The translation block alone calls this room as good as any (0.25 of at most 1/3). The whole matrix does not."""
    true = exp(np.r_[0, 0, np.radians(10), 0.3, -0.1, 0]); f = icp(transform(np.linalg.inv(true), round_room(6000, 1)), round_room(6000, 2))
    assert difference(true, f.T)[1] > 5 and f.overlap > 0.99 and f.rms < 0.03 and f.weakest > 0.2      # wrong, and nothing old says so
    assert f.least < 0.005 and abs(f.motion[2]) > 0.99, (f.least, f.motion)                            # free, and it is the turn about z
    assert icp(room(), room(seed=1)).least > 0.02


def test_least_does_not_depend_on_the_frame():
    P, Q = room(), room(seed=1); far = exp(np.r_[0.3, -0.2, 1.0, 100, 50, 3]); a, b = icp(P, Q), icp(P, transform(far, Q), far)
    assert abs(a.least - b.least) < 1e-6 and np.allclose(transform(far, a.centre), b.centre, atol=1e-4)


def test_observable_step_leaves_the_free_motion_alone():
    g = np.random.default_rng(3); S, N = room(2000), g.normal(size=(2000, 3)); N /= np.linalg.norm(N, axis=1)[:, None]; r = g.normal(0, 0.01, 2000)
    A = plane_system(S, S, N)[1]; assert np.allclose(observable_step(r, S, N, 0.0), np.linalg.solve(A.T @ A, -A.T @ r))
    guess = exp(np.r_[0, 0, np.radians(4), 0, 0, 0]); true = exp(np.r_[0, 0, np.radians(4), 0.3, -0.1, 0])      # the turn from a gyroscope, say
    f = icp(transform(np.linalg.inv(true), round_room(6000, 1)), round_room(6000, 2), guess, observable=0.005)
    assert difference(true, f.T)[0] < 0.02 and difference(true, f.T)[1] < 0.1, difference(true, f.T)         # `converged` may be False: a few points go on changing partners


def test_covariance_against_repeated_noise():
    g = np.random.default_rng(4); S = room(1500) + [4, 3, 0]; N = g.normal(size=S.shape); N[:, 2] *= 0.1; N /= np.linalg.norm(N, axis=1)[:, None]
    T = exp(np.r_[0.1, -0.2, 0.7, 3, 1, 0.5]); A = plane_system(S, S, N)[1]; C = covariance(Fit(T, 0.01, 1, 0, None, 0, True, information=A.T @ A)); X = []
    for _ in range(2000):
        E = np.linalg.inv(T) @ exp(np.linalg.solve(A.T @ A, -A.T @ g.normal(0, 0.01, len(S)))) @ T                     # the error on the right of the pose
        X.append(np.r_[E[2, 1], E[0, 2], E[1, 0], E[:3, 3]])
    sd = np.sqrt(np.diag(C)); assert np.abs((np.cov(np.array(X).T) - C) / np.outer(sd, sd)).max() < 0.12


def matches(seed=0, n=1200, share=0.2):
    g = np.random.default_rng(seed); P = np.c_[g.uniform(-25, 25, (n, 2)), g.uniform(-2, 8, n)]; Q = transform(move, P) + g.normal(0, 0.25, P.shape)
    wrong = g.random(n) > share; Q[wrong] = transform(move, P[wrong]) + g.uniform(-8, 8, (wrong.sum(), 3)); return P, Q


def test_ransac_ends_at_the_same_pose_whatever_it_draws():
    P, Q = matches(); spread = lambda refits: np.ptp([ransac(P, Q, seed=s, samples=10_000, refits=refits)[0][:3, 3] for s in range(6)], axis=0).max()
    assert spread(1) > 0.01 and spread(50) < 0.003, (spread(1), spread(50))


def test_ransac_says_so_when_no_draw_is_valid():
    g = np.random.default_rng(5); P = g.uniform(-1, 1, (30, 3))
    with pytest.raises(ValueError, match="no motion"):
        ransac(P, 100 * P, samples=5_000)                                  # no triangle keeps its edges


def test_draws_needed():
    assert draws_needed(0.5, 0.99) == 35                                   # (7/8)^34 = 0.0107, (7/8)^35 = 0.0093
    assert draws_needed(0.2) == 574
