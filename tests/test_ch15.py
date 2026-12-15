"""Tests for the voxel accumulation of Chapter 15, on a hand-made tile.

    python -m pytest tests            or            python tests/test_ch15.py
"""
import sys, tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labs.ch15.accumulate import pack, unpack, voxelize                # noqa: E402
from labs.ch15.far import classify                                     # noqa: E402


def test_keys_round_trip_including_negative_cells():
    k = np.array([[-5, 3, -1_000_000], [1_048_575, -1_048_576, 0], [0, 0, 0]])
    assert np.array_equal(unpack(pack(k)), k)


def test_voxel_means_counts_and_sweeps():
    # three returns in one 1 cm cell from sweeps 4 and 7, one return in another cell of the same 10 cm cell (sweep 9),
    # one return in a different 10 cm cell; negative coordinates included
    pts = np.array([[0.001, 0.002, -0.003, 4], [0.003, 0.004, -0.005, 4], [0.005, 0.006, -0.007, 7],
                    [0.051, 0.052, -0.053, 9], [-0.151, 0.0, 0.0, 9]], np.float32)
    with tempfile.TemporaryDirectory() as d:
        np.save(Path(d) / "0.npy", pts[:2]); np.save(Path(d) / "1.npy", pts[2:])
        v = voxelize(Path(d))
    assert v["returns"] == 5 and v["n"].sum() == 5 and len(v["p"]) == 3
    i = int(np.argmax(v["n"]))
    assert v["n"][i] == 3 and np.allclose(v["p"][i], pts[:3, :3].astype(np.float64).mean(0), atol=1e-7)
    assert v["nsw"][i] == 3 and v["first"][i] == 4 and v["last"][i] == 9     # its 10 cm cell saw sweeps 4, 7 and 9
    j = int(np.argmin(v["p"][:, 0]))
    assert v["nsw"][j] == 1 and v["first"][j] == v["last"][j] == 9


def test_behind_a_surveyed_wall():
    # K1: a wall at x = 10 m sampled every 1 cm, seen from the origin; a point at 12 m is behind it, one at 8 m is not
    from scipy.spatial import cKDTree
    g = np.arange(-1, 1, 0.01); W = np.c_[np.full(len(g) ** 2, 10.0), np.repeat(g, len(g)), np.tile(g, len(g))]
    P = np.array([[12.0, 0.1, 0.2], [8.0, 0.1, 0.2], [10.2, 0.0, 0.0]]); C = np.zeros((3, 3))
    assert classify(P, C, cKDTree(W)).tolist() == [True, False, False]
    # the point at 12 m is hidden from the origin (nearer) but seen past the wall's edge from (12, 14, 0)
    from labs.ch15.far import clear_view
    Q = np.array([[0.0, 0.0, 0.0], [12.0, 14.0, 0.0], [12.0, 80.0, 0.0]])
    assert clear_view(P[0], Q, cKDTree(W)) == 1


if __name__ == "__main__":
    test_keys_round_trip_including_negative_cells(); test_voxel_means_counts_and_sweeps(); test_behind_a_surveyed_wall(); print("ok")
