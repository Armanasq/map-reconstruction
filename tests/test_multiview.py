"""recon3d/multiview.py against answers known by construction (Chapters 32 and 33). No data needed."""
import numpy as np
import pytest

from recon3d import multiview as V
from recon3d.register import difference, exp, transform

MOVE = exp(np.array([0.05, -0.2, 0.03, 0.6, 0.05, 0.1]))


def scene(seed=32, n=200):
    X = np.random.default_rng(seed).uniform([-5, -3, 4], [5, 3, 15], (n, 3))
    return X, V.unit(X), V.unit(transform(MOVE, X))


def test_skew_and_angle():
    a, b = np.array([1.0, 2, 3]), np.array([-2.0, 0.5, 4])
    assert np.allclose(V.skew(a) @ b, np.cross(a, b)) and np.allclose(V.skew(np.stack([a, b]))[1], V.skew(b))
    small = np.array([[np.sin(1e-9), 0, np.cos(1e-9)]])
    assert abs(V.angle(np.array([[0, 0, 1.0]]), small)[0] - 1e-9) < 1e-15                # arccos would return 0


def test_epipolar_error_by_hand():
    T, a = np.eye(4), np.radians(1); T[0, 3] = 1
    e = V.epipolar_error(V.essential(T), np.array([[0, 0, 1.0]]), np.array([[0, np.sin(a), np.cos(a)]]))
    assert abs(np.degrees(e[0]) - 1) < 1e-12


def test_triangulate_by_hand():
    right = np.eye(4); right[0, 3] = -3
    X = V.triangulate([np.eye(4), right], [np.array([[0, 0, 1.0]]), np.array([[-0.6, 0, 0.8]])])
    assert np.allclose(X, [[0, 0, 4]])


def test_eight_exact_matches_are_enough_and_seven_are_refused():
    X, a, b = scene()
    assert V.epipolar_error(V.eight_point(a[:8], b[:8]), a, b).max() < 1e-9
    with pytest.raises(ValueError):
        V.eight_point(a[:7], b[:7])


def test_every_one_of_the_four_poses_has_the_essential_matrix():
    E = V.essential(MOVE); E = E / np.linalg.norm(MOVE[:3, 3])
    for T in V.four_poses(E):
        F = V.essential(T)
        assert np.linalg.det(T[:3, :3]) > 0.999 and min(np.abs(F - E).max(), np.abs(F + E).max()) < 1e-12


def test_pose_and_motion_with_three_wrong_matches_in_ten():
    X, a, b = scene(); rng = np.random.default_rng(5)
    bad = rng.choice(200, 60, replace=False); b[bad] = V.unit(rng.normal(size=(60, 3)))
    E, ok, _ = V.find_essential(a, b, 1e-6, rng); T, front = V.relative_pose(E, a[ok], b[ok])
    assert np.abs(T[:3, :3] - MOVE[:3, :3]).max() < 1e-10 and np.allclose(T[:3, 3], V.unit(MOVE[:3, 3])) and front.all()
    P, ok, _ = V.find_pose(X, b, 1e-6, rng)
    assert np.abs(P - MOVE).max() < 1e-10 and ok.sum() == 140 and not ok[bad].any()


def test_linear_pose_fails_on_a_plane():
    """A limit that Section 32.4 states. If this test fails, the solver has become better: change the section."""
    X, _, _ = scene(); X[:, 1] = 1.5; b = V.unit(transform(MOVE, X))
    assert difference(MOVE, V.pose_linear(X, b))[0] > 0.1
    assert difference(MOVE, V.pose_refine(exp(np.full(6, 0.03)) @ MOVE, X, b)[0])[0] < 1e-9


def test_derivatives_against_differences():
    X, _, b = scene(n=20); X, b = X[:20], b[:20]; h = 1e-6
    r, Jt, Jp = V.bearing_system(MOVE, X, b)
    for i, e in enumerate(np.eye(6)):
        d = V.bearing_system(exp(h * e) @ MOVE, X, b)[0] - V.bearing_system(exp(-h * e) @ MOVE, X, b)[0]
        assert np.abs(d / (2 * h) - Jt[:, :, i]).max() < 1e-8
    for i, e in enumerate(np.eye(3)):
        d = V.bearing_system(MOVE, X + h * e, b)[0] - V.bearing_system(MOVE, X - h * e, b)[0]
        assert np.abs(d / (2 * h) - Jp[:, :, i]).max() < 1e-8


def test_draws_needed_published_example():
    assert V.draws_needed(0.5, 8) == 1177 and V.draws_needed(0.5, 5) == 146 and V.draws_needed(0.5, 3) == 35
    assert V.draws_needed(1.0, 8) == 1 and V.draws_needed(0.0, 8) == np.inf


def small_problem(cameras=5, points=60, seed=1):
    g = np.random.default_rng(seed); X = g.uniform([-5, -3, 5], [5, 3, 15], (points, 3))
    T = np.array([exp(np.r_[g.normal(0, 0.05, 3), -0.5 * k, 0.02 * k, 0.05 * k]) for k in range(cameras)])
    cam, pt = np.repeat(np.arange(cameras), points), np.tile(np.arange(points), cameras)
    see = g.random(len(cam)) < 0.8
    cam, pt = cam[see], pt[see]
    b = V.unit(np.einsum("nij,nj->ni", T[cam, :3, :3], X[pt]) + T[cam, :3, 3])
    return g, T, X, cam, pt, b


def dense(U, V_, W):
    c, p = len(U), len(V_); H = np.zeros((6 * c + 3 * p, 6 * c + 3 * p))
    for i in range(c): H[6 * i:6 * i + 6, 6 * i:6 * i + 6] = U[i]
    for j in range(p): H[6 * c + 3 * j:6 * c + 3 * j + 3, 6 * c + 3 * j:6 * c + 3 * j + 3] = V_[j]
    H[:6 * c, 6 * c:] = W.transpose(0, 2, 1, 3).reshape(6 * c, 3 * p); H[6 * c:, :6 * c] = H[:6 * c, 6 * c:].T
    return H


def test_points_first_gives_the_step_of_the_whole_system():
    g, T, X, cam, pt, b = small_problem()
    _, U, Vb, W, gc, gp = V.ba_blocks(T, X + g.normal(0, 0.05, X.shape), cam, pt, b)
    U = U + 1e-3 * np.eye(6); Vb = Vb + 1e-3 * np.eye(3)
    dc, dp = V.solve_points_first(U, Vb, W, gc, gp)
    x = np.linalg.solve(dense(U, Vb, W), -np.r_[gc.ravel(), gp.ravel()])
    assert np.allclose(np.r_[dc.ravel(), dp.ravel()], x, atol=1e-10)


def test_seven_directions_cost_nothing():
    _, T, X, cam, pt, b = small_problem()
    _, U, Vb, W, _, _ = V.ba_blocks(T, X, cam, pt, b)
    w = np.linalg.eigvalsh(dense(U, Vb, W))
    assert (np.abs(w) < 1e-12).sum() == 7 and w[7] > 1e-7


def test_bundle_adjustment_finds_the_scene_up_to_a_similarity():
    g, T, X, cam, pt, b = small_problem()
    start = np.array([T[0]] + [exp(g.normal(0, 0.01, 6)) @ P for P in T[1:]])
    Tn, Xn, cost = V.bundle_adjust(start, X + g.normal(0, 0.1, X.shape), cam, pt, b)
    s, R, t = V.similarity(Xn, X)
    assert cost[-1] < 1e-20 and np.all(np.diff(cost) < 0) and np.abs(s * Xn @ R.T + t - X).max() < 1e-8
    assert np.array_equal(Tn[0], T[0])


def test_similarity_known_answer_and_no_mirror():
    P = np.random.default_rng(3).normal(size=(50, 3)) * [10, 5, 0.01]; M = exp(np.array([0.3, -1.2, 2.0, 0, 0, 0]))[:3, :3]
    Q = 1.7 * P @ M.T + [4, -2, 9]; s, R, t = V.similarity(P, Q)
    assert abs(s - 1.7) < 1e-12 and np.allclose(R, M) and np.allclose(t, [4, -2, 9])
    assert np.linalg.det(V.similarity(P * [1, 1, -1], Q)[1]) > 0


def test_tracks_by_hand():
    """Feature 0 of image 0 runs through three images; two features of image 1 joined to one of image 2 contradict each other."""
    m = {(0, 1): np.array([[0, 5], [1, 6]]), (1, 2): np.array([[5, 2], [6, 3]]), (0, 2): np.array([[4, 3]])}
    rows = V.join_tracks(m, [10, 10, 10])
    assert sorted(map(tuple, rows)) == [(0, 0, 0), (1, 5, 0), (2, 2, 0)]


def test_reconstruct_a_walk_of_eight_images():
    g = np.random.default_rng(8); X = g.uniform([-8, -3, 3], [8, 3, 25], (500, 3))
    T = np.array([exp(np.r_[g.normal(0, 0.04, 3), 0.3 * np.sin(k), 0.0, -0.8 * k]) for k in range(8)])
    Y = np.einsum("cij,nj->cni", T[:, :3, :3], X) + T[:, None, :3, 3]
    see = Y[:, :, 2] > 1; feat = [np.flatnonzero(s) for s in see]
    b = [V.unit(V.unit(Y[c][feat[c]]) + g.normal(0, 1e-4, (len(feat[c]), 3))) for c in range(8)]
    m = {}
    for i in range(8):
        for j in range(i + 1, min(i + 4, 8)):
            _, p, q = np.intersect1d(feat[i], feat[j], return_indices=True); m[i, j] = np.c_[p, q]
    Tn, Xn, rows, used = V.reconstruct(b, m, (0, 1), 2e-3, g)
    C = np.array([V.centre(P) for P in Tn]); G = np.array([V.centre(P) for P in T]); s, R, t = V.similarity(C, G)
    assert np.isfinite(Tn).all() and np.isfinite(Xn[:, 0]).sum() > 400 and len(rows) == len(used)
    assert np.abs(s * C @ R.T + t - G).max() < 5e-3


def test_match_by_hand():
    deg = lambda *a: np.c_[np.cos(np.radians(a)), np.sin(np.radians(a))]
    one, two = deg(0, 40, 80, 170), deg(2, 43, 78, 83, 300)
    assert V.match(one, two).tolist() == [[0, 0], [1, 1], [2, 2]] and V.match(one, two, ratio=0.6).tolist() == [[0, 0], [1, 1]]


def test_pose_gap_does_not_depend_on_the_origin_of_the_world():
    """Two cameras at one place, turned by 1 degree, 40 m from the origin: no distance between them."""
    c = np.array([40.0, 0, 0]); A = np.eye(4); A[:3, 3] = -c
    B = exp(np.array([0, np.radians(1), 0, 0, 0, 0])) @ A
    d, a = V.pose_gap(A, B)
    assert d < 1e-12 and abs(a - 1) < 1e-9 and difference(A, B)[0] > 0.6
