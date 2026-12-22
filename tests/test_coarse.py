"""recon3d/coarse.py, written on Chapter 27's build page: a rough pose with no guess."""
import numpy as np
import pytest

from recon3d.coarse import coarse, kabsch_batch, mutual_pairs, ransac
from recon3d.register import difference, exp, kabsch, transform


def test_kabsch_batch_equals_kabsch_row_by_row():
    g = np.random.default_rng(0); P, Q = g.normal(size=(20, 3, 3)), g.normal(size=(20, 3, 3)); R, t = kabsch_batch(P, Q)
    for i in range(20):
        T = kabsch(P[i], Q[i]); assert np.allclose(T[:3, :3], R[i]) and np.allclose(T[:3, 3], t[i])


def test_mutual_pairs_by_hand():
    s, t = np.array([[0.0], [1.0], [1.1]]), np.array([[1.04], [5.0], [0.1]])      # 1 and 2 both want 0, which wants 1; nothing wants t[1]
    i, j = mutual_pairs(s, t); assert sorted(zip(i.tolist(), j.tolist())) == [(0, 2), (1, 0)]


def test_ransac_finds_the_motion_most_matches_agree_on():
    g = np.random.default_rng(1); move = exp(np.r_[0.4, -0.2, 1.0, 5, -3, 1]); P = g.uniform(-20, 20, (200, 3)); Q = transform(move, P)
    Q[80:] = g.uniform(-20, 20, (120, 3))                                          # 60 % of the matches are wrong
    T, n = ransac(P, Q, samples=20_000); assert n >= 80 and np.allclose(difference(move, T), 0, atol=1.0)
    with pytest.raises(ValueError):
        ransac(P[:2], P[:2])


def test_coarse_recovers_a_large_motion():
    """A room with furniture seen again after a turn of 120 degrees and 3 m, far outside ICP's reach."""
    g = np.random.default_rng(2)
    box = lambda c, s, n: np.concatenate([np.insert(g.uniform(0, 1, (n, 2)), a, v, axis=1) for a in range(3) for v in (0.0, 1.0)]) * s + c
    P = np.concatenate([box([-8, -6, -1.5], [16, 11, 5], 12_000), box([-5, -4, -1.5], [2, 1, 1.5], 3_000), box([2, 1, -1.5], [1, 3, 2.5], 3_000), box([4, -5, -1.5], [3, 1.5, 1], 3_000)])
    move = exp(np.r_[0, 0, np.radians(120), 3, 0, 0.2]); metres, degrees = difference(move, coarse(P, transform(move, P)))
    assert metres < 0.5 and degrees < 5, (metres, degrees)
