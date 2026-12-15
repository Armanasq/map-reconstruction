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


if __name__ == "__main__":
    test_one_point_per_block_gives_the_binomial_error(); test_identical_blocks_count_once()
    test_pairing_cancels_shared_variation(); print("ok")
