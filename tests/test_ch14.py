"""Tests for the de-skewing methods of Chapter 14, on a synthetic sweep with a known answer.

    python -m pytest tests            or            python tests/test_ch14.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labs.ch14.deskew import d0, world                                # noqa: E402
from recon3d import spires as S                                       # noqa: E402


def sweep(rate_deg=45.0, accel=0.0):
    ts = np.arange(0, 1.0001, 0.05); T = np.tile(np.eye(4), (len(ts), 1, 1))
    T[:, :3, :3] = Rotation.from_euler("z", (rate_deg * ts + 0.5 * accel * ts ** 2)[:, None], degrees=True).as_matrix(); T[:, 0, 3] = 1.2 * ts
    rng = np.random.default_rng(5); n = 2000
    w = np.c_[np.full(n, 10.0), rng.uniform(-5, 5, n), rng.uniform(-1, 1, n)]; t = rng.uniform(0.4, 0.5, n)
    G = np.linalg.inv(S.interp(ts, T, t) @ S.T_BASE_LIDAR)
    return ts, T, np.einsum("nij,nj->ni", G[:, :3, :3], w) + G[:, :3, 3], t, w


def test_point_recovers_the_wall():
    assert d0()["PASS"]


def test_constant_velocity_is_exact_at_constant_rates():
    ts, T, p, t, w = sweep()
    assert np.abs(world(p, t, ts, T, "cv") - w).max() < 1e-9


def test_more_bins_means_less_error():
    ts, T, p, t, w = sweep()
    err = [np.linalg.norm(world(p, t, ts, T, m) - w, axis=1).max() for m in ("single", "bins2", "bins5", "bins25")]
    assert all(a > b for a, b in zip(err, err[1:]))
    # with K bins the time error is at most half a bin, 0.05 / K s: for 25 bins, 2 ms of 45 deg/s at 11.2 m plus 1.2 m/s
    assert err[-1] <= (np.radians(45) * 11.2 + 1.2) * 0.1 / 25 / 2 * 1.01


if __name__ == "__main__":
    test_point_recovers_the_wall(); test_constant_velocity_is_exact_at_constant_rates(); test_more_bins_means_less_error(); print("ok")
