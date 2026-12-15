"""Tests for the Kabsch fit and the Allan deviation of Chapter 8, on signals with known answers.

    python -m pytest tests            or            python tests/test_ch08.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labs.ch08.imu import allan, kabsch, angle                       # noqa: E402


def test_kabsch_recovers_a_rotation():
    rng = np.random.default_rng(8); R = Rotation.from_rotvec([0.3, -1.2, 0.5]).as_matrix()
    b = rng.normal(size=(500, 3)); a = b @ R.T + rng.normal(0, 1e-3, (500, 3))
    assert angle(kabsch(a, b) @ R.T) < 0.01


def test_allan_of_white_noise_falls_as_one_over_root_tau():
    rng = np.random.default_rng(9); dt, s = 0.01, 0.5; x = rng.normal(0, s, (200_000, 3))
    for tau, ad in allan(x, dt, [0.1, 1, 10]):
        assert abs(ad / (s * np.sqrt(dt / tau)) - 1) < 0.1             # sigma_A(tau) = sigma sqrt(dt / tau)


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn(); print("ok", k)
