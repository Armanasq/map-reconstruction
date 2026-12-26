import numpy as np
from recon3d import passes as Q


def sheet(x, n=4, size=0.05):
    """n x n elements of a wall at depth x, one per voxel, facing the sensor."""
    j, l = np.meshgrid(np.arange(n), np.arange(n), indexing="ij"); k = np.c_[np.full(n * n, int(np.floor(x / size))), j.ravel(), l.ravel()]
    c = (k + 0.5) * size; c[:, 0] = x
    return k, c, np.tile([1.0, 0, 0], (n * n, 1))


def test_three_walls_by_hand():
    parts = [sheet(x) for x in (1.01, 2.01, 3.01)]; k, c, n = (np.concatenate([p[i] for p in parts]) for i in range(3))
    y = np.array([0.075, 0.075]); o = np.array([[0, *y]] * 3); p = np.array([[3.0, *y], [2.03, *y], [1.5, *y]])
    h, m = Q.count(o, p, k, c, n); at = 5                                       # element (1, 1) of each wall
    # beam 1 passes walls 1 and 2 and ends at 3; beam 2 passes 1 and ends at 2; beam 3 passes 1 and ends in the air
    assert [m[at], m[16 + at], m[32 + at]] == [3, 1, 0] and [h[at], h[16 + at], h[32 + at]] == [0, 1, 1]
    assert h.sum() == 2 and m.sum() == 4


def test_a_grazing_beam_on_the_floor_passes_nothing():
    g = np.arange(100); k = np.stack(np.meshgrid(g, [0], [0], indexing="ij"), -1).reshape(-1, 3); c = (k + 0.5) * 0.05; c[:, 2] = 0.02 + 0.004 * (-1.0) ** g
    n = np.tile([0, 0, 1.0], (len(k), 1)); o = np.array([[0.0, 0.025, 0.3]]); p = np.array([[4.5, 0.025, 0.018]])
    h, m = Q.count(o, p, k, c, n); assert m.sum() == 0 and h.sum() == 1


def test_first_echo_probabilities_add_up_and_the_count_is_the_maximum():
    p = np.array([0.2, 0.5, 0.9]); first = p * np.r_[1, np.cumprod(1 - p)[:-1]]; assert abs(first.sum() + np.prod(1 - p) - 1) < 1e-12
    h, m = np.array([3, 0, 7]), np.array([9, 4, 0]); best = Q.stops(h, m); assert np.allclose(best, [0.25, 0, 1])
    for e in (0.01, 0.05):
        assert Q.loglik(np.clip(best + e, 0, 1), h, m) < Q.loglik(best, h, m) and Q.loglik(np.clip(best - e, 0, 1), h, m) < Q.loglik(best, h, m)


def test_probabilities_are_recovered():
    rng = np.random.default_rng(3); parts = [sheet(x, 20) for x in (1.01, 2.01, 3.01)]; k, c, n = (np.concatenate([q[i] for q in parts]) for i in range(3))
    true = rng.uniform(0.02, 0.98, len(k)); N = 200_000; yz = rng.uniform(0, 1.0, (N, 2)); e = (np.floor(yz / 0.05).astype(int) @ [20, 1])
    stop = rng.random((N, 3)) < true[e[:, None] + np.array([0, 400, 800])]; w = np.where(stop.any(1), stop.argmax(1), 3); depth = np.array([1.01, 2.01, 3.01, 9.0])[w] + rng.normal(0, 0.02, N)
    h, m = Q.count(np.c_[np.zeros(N), yz], np.c_[depth, yz], k, c, n); seen = h + m
    assert h.sum() == (w < 3).sum() and np.all(seen[:400] == np.bincount(e, minlength=400))
    lo, hi = Q.interval(h, m); inside = ((lo <= true) & (true <= hi))[seen >= 20]; assert len(inside) > 900 and 0.93 < inside.mean() < 0.97


def test_rule():
    assert Q.stays(np.array([1, 1, 0, 0]), np.array([2, 3, 1, 0])).tolist() == [True, False, False, True]


def test_elements_of_two_triangles():
    v = np.array([[0.01, 0.01, 0.02], [0.04, 0.01, 0.02], [0.04, 0.04, 0.02], [0.01, 0.04, 0.02]]); k, c, n, of = Q.elements(v, np.array([[0, 1, 2], [0, 2, 3]]))
    assert k.tolist() == [[0, 0, 0]] and np.allclose(c, [[0.025, 0.025, 0.02]]) and np.allclose(abs(n), [[0, 0, 1]]) and of.tolist() == [0, 0]
