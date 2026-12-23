"""recon3d.observations (Chapter 20): the law of the mean, the error to a survey plane, and the split into shared and own."""
import numpy as np
from scipy.spatial import cKDTree
from recon3d import observations as Q


def test_expected_error_by_hand():
    assert np.isclose(Q.expected_error(100, 1, 0.02), 0.002)
    assert np.isclose(Q.expected_error(100, 50, 0.0, pose=0.02), 0.002)          # returns of one sweep do not help
    assert np.isclose(Q.expected_error(10_000, 100, 0.02, 0.02, 0.02), 0.02, rtol=0.01)


def test_memory_against_the_double_sum():
    for S, L in ((1, 5.0), (7, 3.0), (400, 40.0)):
        i = np.arange(S); C = np.exp(-np.abs(i[:, None] - i) / L)
        assert np.isclose(Q.expected_error(S, 1, 0.0, pose=1.0, memory=L), np.sqrt(C.sum()) / S)


def test_expected_error_against_simulation():
    g = np.random.default_rng(0); S, m = 12, 5
    r = 0.01 + g.normal(0, 0.02, (20_000, S, 1)) + g.normal(0, 0.03, (20_000, S, m))
    assert np.isclose(np.sqrt((r.mean((1, 2)) ** 2).mean()), Q.expected_error(S, m, 0.03, 0.02, 0.01), rtol=0.02)


def test_slope_of_a_known_law():
    n = np.array([3, 10, 40, 200]); assert np.isclose(Q.slope(n, 7 / np.sqrt(n)), -0.5)


def test_plane_offset_sign_size_and_missing_survey():
    g = np.arange(-0.2, 0.2, 0.01); x, y = np.meshgrid(g, g); flat = np.c_[x.ravel(), y.ravel(), 0 * x.ravel()]; tree = cKDTree(flat)
    q = np.array([[0.005, 0.005, 0.004], [0.005, 0.005, -0.004], [5.0, 0, 0]]); up = q + [0, 0, 3.0]
    e, n = Q.plane_offset(q, flat, tree, up); assert np.allclose(n[:2], [0, 0, 1]) and np.allclose(e[:2], [0.004, -0.004]) and np.isnan(e[2])
    assert np.allclose(Q.plane_offset(q, flat, tree, q - [0, 0, 3.0])[0][:2], [-0.004, 0.004])


def test_plane_offset_agrees_with_the_lab():
    import labs.ch20.obs as O
    g = np.random.default_rng(1); s = np.c_[g.uniform(0, 1, (8000, 2)), g.normal(0, 0.002, 8000)]; q = np.c_[g.uniform(0, 1, (500, 2)), g.normal(0, 0.02, 500)]
    tree = cKDTree(s); old = dict(O.G); O.G.update(survey=s, tree=tree)
    try:
        lab = O.plane_dist(q)
    finally:
        O.G.clear(); O.G.update(old)
    assert np.allclose(np.abs(Q.plane_offset(q, s, tree, q + [0, 0, 3.0])[0]), lab, atol=1e-12)


def test_surface_of_a_plane_and_its_seer():
    g = np.random.default_rng(2); n = 60_000; o = np.c_[g.uniform(0, 1, (n, 2)), np.full(n, 3.0)]; p = np.c_[g.uniform(0, 1, (n, 2)), np.full(n, 0.013)]
    v, front, f = Q.surface(o, p, np.array([0.0, 0.0]), 1.0)
    inner = np.all((v[:, :2] > 0.1) & (v[:, :2] < 0.9), 1); assert np.abs(np.median(v[inner, 2]) - 0.013) < 1e-3 and np.allclose(front[:, 2], 3.0) and f.max() < len(v)


def test_shared_and_own_recovers_what_was_put_in():
    g = np.random.default_rng(3); c = g.normal(0.004, 0.01, 200_000); s, w = Q.shared_and_own(c + g.normal(0, 0.005, len(c)), c + g.normal(0, 0.005, len(c)))
    assert np.isclose(s, np.hypot(0.004, 0.01), rtol=0.01) and np.isclose(w, 0.005, rtol=0.01)


def test_cell_means_drops_thin_cells_and_far_vertices():
    v = np.array([[0.01, 0, 0]] * 3 + [[0.51, 0, 0]] * 2 + [[0.02, 0, 0]]); e = np.array([0.001, 0.002, 0.003, 0.009, 0.009, 0.5])
    k, m = Q.cell_means(v, e); assert len(k) == 1 and np.isclose(m[0], 0.002)
