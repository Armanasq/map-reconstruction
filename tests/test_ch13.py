"""Tests for the paired block bootstrap of Chapter 13, against the binomial standard error.

    python -m pytest tests            or            python tests/test_ch13.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labs.ch13.floor import boot                                     # noqa: E402
from labs.ch13.replicates import judge                               # noqa: E402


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


def equal_maps(rng, maps=20, blocks=256, group=1):
    """Hits and points of equal maps on blocks of 10 m; the noise is shared by `group` neighbours along x."""
    x, y = (v.ravel() * 10 for v in np.meshgrid(np.arange(16), np.arange(16))); n = np.full((maps, blocks), 1000.0)
    noise = rng.normal(size=(maps, blocks))[:, np.arange(blocks) // group]; return n * (0.8 + 0.05 * noise), n, x, y


def test_the_factor_is_one_for_independent_blocks_and_two_for_groups_of_four():
    rng = np.random.default_rng(5)
    for group, truth in ((1, 1), (4, 2)):
        got = [judge(*equal_maps(rng, group=group))["blocks"]["10"]["factor"] for _ in range(60)]; assert abs(np.median(got) / truth - 1) < 0.1


def test_judge_by_hand():
    # three maps with 50 points in each of two squares. Hits (40, 40), (41, 40), (41, 41): precision 0.80, 0.81, 0.82
    n = np.full((3, 2), 50.0); h = np.array([[40, 40], [41, 40], [41, 41.0]]); r = judge(h, n, np.array([0, 40]), np.array([0, 0]))
    b = r["blocks"]["10"]; assert np.isclose(b["factor"] * b["error"], np.sqrt(2) * 0.01) and np.isclose(r["mde"], 2.8 * np.sqrt(2) * 0.01)
    # the squares deviate from their map's precision by (0, 0), (+.5, -.5) and (0, 0) hits of 100 points, so two of the three pairs
    # have the error sqrt(.005^2 + .005^2) and one has none
    assert np.isclose(b["error"], 2 / 3 * np.sqrt(2) * 0.005) and b["blocks"] == 2
    assert np.isclose(b["factor_range"][0] / b["factor"], np.sqrt(2 / 7.3778), atol=1e-3)


if __name__ == "__main__":
    test_one_point_per_block_gives_the_binomial_error(); test_identical_blocks_count_once()
    test_pairing_cancels_shared_variation(); print("ok")
