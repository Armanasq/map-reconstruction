"""Test for the Umeyama alignment of Chapter 10, on a transform with a known answer.

    python -m pytest tests            or            python tests/test_ch10.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labs.ch10.inventory import umeyama                               # noqa: E402


def test_umeyama_recovers_rotation_translation_and_scale():
    rng = np.random.default_rng(10); b = rng.normal(0, 20, (300, 3))
    R = Rotation.from_rotvec([0.2, -0.4, 1.1]).as_matrix(); t = np.array([5.0, -3.0, 0.5])
    s, R_, t_ = umeyama(1.005 * b @ R.T + t, b, scale=True)
    assert abs(s - 1.005) < 1e-9 and np.allclose(R_, R) and np.allclose(t_, t)
    s, R_, t_ = umeyama(b @ R.T + t, b)
    assert s == 1.0 and np.allclose(R_, R) and np.allclose(t_, t)


if __name__ == "__main__":
    test_umeyama_recovers_rotation_translation_and_scale(); print("ok")
