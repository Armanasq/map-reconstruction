"""Tests for recon3d.camera (Chapter 7) against values worked out by hand.

    python -m pytest tests            or            python tests/test_ch07.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recon3d.camera import Fisheye                                   # noqa: E402

CAM = Fisheye(698.0, 699.0, 712.0, 560.0, [-0.04, -0.002, 0.003, -0.002])


def test_axis_and_a_hand_case():
    assert np.allclose(CAM.project([[0, 0, 5.0]]), [[712, 560]])
    t = np.pi / 4; td = t * (1 - 0.04 * t ** 2 - 0.002 * t ** 4 + 0.003 * t ** 6 - 0.002 * t ** 8)
    assert np.allclose(CAM.project([[1.0, 0, 1.0]]), [[712 + 698 * td, 560]], atol=1e-9)
    assert np.allclose(CAM.project([[0, -2.0, 2.0]]), [[712, 560 - 699 * td]], atol=1e-9)


def test_pure_equidistant_against_pinhole():
    cam = Fisheye(500.0, 500.0, 0.0, 0.0, [0, 0, 0, 0])                # r = f theta, against f tan theta
    for deg in (10, 30, 50, 70):
        t = np.radians(deg); u = cam.project([[np.sin(t), 0, np.cos(t)]])[0, 0]
        assert abs(u - 500 * t) < 1e-9 and u < 500 * np.tan(t)


def test_round_trip_over_the_image():
    u, v = np.meshgrid(np.linspace(0, 1439, 61), np.linspace(0, 1079, 46)); uv = np.c_[u.ravel(), v.ravel()]
    ray = CAM.unproject(uv)
    assert np.allclose(np.linalg.norm(ray, axis=1), 1, atol=1e-12)
    assert np.abs(CAM.project(ray) - uv).max() < 1e-8


def test_pinhole_map_keeps_straight_lines_straight():
    X = np.c_[np.linspace(-2, 2, 50), np.full(50, 0.7), np.full(50, 3.0)]        # a straight line in space
    uv = CAM.project(X); r = CAM.unproject(uv); a = r[:, :2] / r[:, 2:]
    a = a - a.mean(0); s = np.linalg.svd(a, compute_uv=False)
    assert s[1] / s[0] < 1e-10                                                  # collinear after undistortion
    q = uv - uv.mean(0); s = np.linalg.svd(q, compute_uv=False)
    assert s[1] / s[0] > 1e-3                                                   # curved in the fisheye image


def test_a_pixel_without_a_ray_is_marked():
    # theta_d(theta) = theta - 0.1 theta^3 is largest at theta = sqrt(10 / 3) = 1.826, where it is 1.217: no ray lands farther out
    cam = Fisheye(100.0, 100.0, 0.0, 0.0, [-0.1, 0, 0, 0]); uv = np.array([[100.0, 0], [121.0, 0], [122.5, 0], [200.0, 0]])
    r = cam.unproject(uv, iters=60, nan_outside=True)
    assert np.isfinite(r[:, 0]).tolist() == [True, True, False, False] and np.abs(cam.project(r[:2]) - uv[:2]).max() < 1e-6
    assert np.isfinite(cam.unproject(uv[2:])).all()                    # the default says nothing about it
    inside = np.array([[0.0, 0], [719, 500]]); assert np.array_equal(CAM.unproject(inside), CAM.unproject(inside, nan_outside=True))


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn(); print("ok", k)
