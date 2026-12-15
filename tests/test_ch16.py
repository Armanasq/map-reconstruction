"""Tests for the mesh sampling and trimming of Chapter 16, on hand-made triangles.

    python -m pytest tests            or            python tests/test_ch16.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labs.ch16.surfaces import sample, trim                             # noqa: E402

SQUARE_V = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
SQUARE_F = np.array([[0, 1, 2], [0, 2, 3]])


def test_sample_count_follows_area():
    # 1 m^2 at one point per (2 cm)^2 is 2,500 points on average; each triangle rounds stochastically, so +-2
    n = [len(sample(SQUARE_V, SQUARE_F, np.random.default_rng(k), 0.02)) for k in range(20)]
    assert all(2498 <= x <= 2502 for x in n)


def test_samples_are_uniform_on_a_triangle():
    # the mean of uniform samples on a triangle is its centroid; 250,000 samples put it within 2 mm
    X = sample(SQUARE_V, SQUARE_F[:1], np.random.default_rng(0), 0.001)
    assert np.allclose(X.mean(0), SQUARE_V[[0, 1, 2]].mean(0), atol=0.002) and np.allclose(X[:, 2], 0)


def test_trim_drops_triangles_far_from_the_points():
    V = np.r_[SQUARE_V, [[5.0, 5, 0]]]; F = np.array([[0, 1, 2], [0, 2, 3], [2, 3, 4]])
    P = SQUARE_V + 0.01                                                   # input points near the square's corners only
    assert trim(V, F, P)[1].tolist() == [[0, 1, 2], [0, 2, 3]]


if __name__ == "__main__":
    test_sample_count_follows_area(); test_samples_are_uniform_on_a_triangle(); test_trim_drops_triangles_far_from_the_points(); print("ok")
