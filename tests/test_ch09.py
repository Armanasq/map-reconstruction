"""Tests for the Chapter 9 edge detector and score, on inputs with known answers.

    python -m pytest tests            or            python tests/test_ch09.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labs.ch09.project import CAP, edge_returns, score                 # noqa: E402


def sweep(r):
    """One ring, 0.5 deg apart, at ranges r."""
    az = np.radians(np.arange(len(r)) * 0.5)
    a = np.zeros(len(r), [("x", "f4"), ("y", "f4"), ("z", "f4"), ("ring", "u2"), ("timestamp", "f8")])
    a["x"], a["y"], a["ring"] = r * np.cos(az), r * np.sin(az), 7
    return a


def test_edge_returns_mark_the_near_side_of_a_step():
    r = np.r_[np.full(10, 5.0), np.full(10, 12.0), np.full(10, 5.2)]          # wall, gap to a far wall, wall
    idx, rr = edge_returns(sweep(r))
    assert sorted(idx.tolist()) == [9, 20] and np.allclose(sorted(rr), [5.0, 5.2], atol=1e-5)


def test_small_steps_are_not_edges():
    r = 5.0 + 0.2 * (np.arange(30) % 2)                                         # 20 cm < max(0.3, 0.5) m
    assert len(edge_returns(sweep(r))[0]) == 0


def test_score_reads_the_distance_map_and_caps_it():
    D = np.tile(np.arange(100.0), (80, 1))                                      # distance = column index
    uv = np.c_[np.r_[np.full(60, 4.0), np.full(40, 90.0)], np.full(100, 10.0)]
    assert abs(score(D, uv) - (60 * 4 + 40 * CAP) / 100) < 1e-9
    assert np.isnan(score(D, uv[:49]))                                          # fewer than 50 land


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn(); print("ok", k)
