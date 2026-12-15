"""Test for the reconstruction metrics of Chapter 12, on three map points and two reference points worked by hand.

    python -m pytest tests            or            python tests/test_ch12.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recon3d.metrics import distances, scores                        # noqa: E402


def test_metrics_match_hand_values():
    a = np.array([[0, 0, 0], [0.04, 0, 0], [1, 0, 0]])               # reconstruction
    b = np.array([[0, 0, 0], [0, 0, 0.2]])                           # reference
    d_acc, d_cmp = distances(a, b), distances(b, a)
    assert np.allclose(d_acc, [0, 0.04, 1]) and np.allclose(d_cmp, [0, 0.2])
    s = scores(d_acc, d_cmp, thresholds=(0.04, 0.05))
    assert np.isclose(s["accuracy"], 1.04 / 3) and np.isclose(s["completeness"], 0.1)
    assert np.isclose(s["chamfer"], (1.04 / 3 + 0.1) / 2) and s["hausdorff"] == 1.0
    at = s["at"]["0.05"]
    assert np.isclose(at["precision"], 2 / 3) and at["recall"] == 0.5 and np.isclose(at["f_score"], 4 / 7)
    assert np.isclose(s["at"]["0.04"]["precision"], 1 / 3)            # strict: the point at exactly 0.04 is a miss


def test_empty_overlap_gives_zero_f_score():
    s = scores(np.array([1.0]), np.array([1.0]), thresholds=(0.05,))
    assert s["at"]["0.05"] == dict(precision=0.0, recall=0.0, f_score=0.0)


if __name__ == "__main__":
    test_metrics_match_hand_values(); test_empty_overlap_gives_zero_f_score(); print("ok")
