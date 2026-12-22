"""Tests for the paired block bootstrap of Chapter 13, against the binomial standard error.

    python -m pytest tests            or            python tests/test_ch13.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labs.ch13.floor import boot                                     # noqa: E402


def test_one_point_per_block_gives_the_binomial_error():
    rng = np.random.default_rng(1); n, p = 4000, 0.3
    h = rng.random(n) < p; k = np.arange(n)
    (r,) = boot([k], [h], 2000, rng)
    se = np.sqrt(h.mean() * (1 - h.mean()) / n)
    assert abs(r.std() / se - 1) < 0.1


def test_identical_blocks_count_once():
    # 100 blocks of 50 points that all agree: the error is that of 100 draws, not 5,000
    rng = np.random.default_rng(2); hb = rng.random(100) < 0.4
    k = np.repeat(np.arange(100), 50); h = np.repeat(hb, 50)
    (r,) = boot([k], [h], 2000, rng)
    se = np.sqrt(hb.mean() * (1 - hb.mean()) / 100)
    assert abs(r.std() / se - 1) < 0.1


def test_pairing_cancels_shared_variation():
    rng = np.random.default_rng(3); k = np.repeat(np.arange(200), 20); h = rng.random(4000) < 0.5
    a, b = boot([k, k], [h, h], 500, rng)
    assert a.std() > 0 and np.all(a == b)


def test_points_that_agree_within_a_block_count_once():
    # 400 blocks of 50 points that all share one outcome hold 400 observations, not 20,000: the binomial error is 7 times too small
    rng = np.random.default_rng(2); n, m = 400, 50; b = rng.random(n) < 0.3; k = np.repeat(np.arange(n), m); h = np.repeat(b, m)
    (r,) = boot([k], [h], 2000, rng); p = b.mean()
    assert abs(r.std() / np.sqrt(p * (1 - p) / n) - 1) < 0.1 and r.std() > 6 * np.sqrt(p * (1 - p) / (n * m))


def test_sets_that_are_equal_differ_by_nothing():
    rng = np.random.default_rng(3); k = rng.integers(0, 50, 1000); h = rng.random(1000) < 0.5
    a, b = boot([k, k], [h, h], 100, rng); assert np.array_equal(a, b)


if __name__ == "__main__":
    test_one_point_per_block_gives_the_binomial_error(); test_identical_blocks_count_once()
    test_pairing_cancels_shared_variation(); print("ok")
