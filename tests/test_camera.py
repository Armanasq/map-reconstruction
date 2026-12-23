"""More tests for recon3d.camera (Chapter 7): undistortion, the last angle, and the calibration on a made-up target."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recon3d.camera import Fisheye, bilinear, calibrate, last_angle, off_line, off_plane, reprojection, seen, undistort  # noqa: E402
from recon3d.se3 import exp_so3                                        # noqa: E402

CAM = Fisheye(698.0, 699.0, 712.0, 560.0, [-0.04, -0.002, 0.003, -0.002])


def test_against_colmap():
    """An outside implementation. COLMAP counts pixels from the corner of the image, so everything moves by one half."""
    import pycolmap
    u, v = np.meshgrid(np.arange(0, 1440, 40), np.arange(0, 1080, 40)); uv = np.c_[u.ravel(), v.ravel()].astype(float)
    theirs = pycolmap.Camera(model="OPENCV_FISHEYE", width=1440, height=1080, params=[698.0, 699.0, 712.5, 560.5, *CAM.k])
    assert np.abs(np.array([theirs.img_from_cam(r) for r in CAM.unproject(uv)]) - 0.5 - uv).max() < 1e-9


def test_bilinear_by_hand():
    image = np.array([[0.0, 10], [20, 40]])
    got = bilinear(image, np.array([[0, 0], [1, 1], [0.5, 0], [0.25, 0.5], [1.01, 0], [-0.01, 0]]))
    assert np.allclose(got[:4], [0, 40, 5, 0.5 * 2.5 + 0.5 * 25]) and np.isnan(got[4:]).all()
    assert bilinear(np.dstack([image] * 3), np.array([[0.5, 0]])).shape == (1, 3)


def test_undistorted_image_of_a_plane_wave():
    """Brightness that depends on the ray's X/Z alone must come out as straight, evenly spaced columns."""
    u, v = np.meshgrid(np.arange(1440.0), np.arange(1080.0))
    r = CAM.unproject(np.c_[u.ravel(), v.ravel()])
    image = (100 + 50 * r[:, 0] / np.maximum(r[:, 2], 0.2)).reshape(1080, 1440)
    view = undistort(image, CAM, 500.0, 801, 401)
    assert np.allclose(view, 100 + 50 * (np.arange(801) - 400) / 500, atol=1e-3)


def test_last_angle():
    t = last_angle([-0.04, 0, 0, 0])                                   # 1 - 0.12 t^2 = 0
    assert np.isclose(t, np.sqrt(1 / 0.12)) and last_angle([0.01, 0, 0, 0]) == np.inf
    beyond = np.array([[np.sin(2.5), 0, np.cos(2.5)], [0, 0, 1.0]])
    assert np.isfinite(CAM.project(beyond)).all() and np.isnan(seen(CAM, beyond)[0]).all() and np.isfinite(seen(CAM, beyond)[1]).all()


def test_lines_and_planes():
    X = np.array([-1.5, -0.4, 2.0]) + np.linspace(0, 1, 100)[:, None] * [3, 0.5, 0.5]
    uv = CAM.project(X)
    assert np.abs(off_line(uv)).max() > 1 and np.abs(off_plane(CAM.unproject(uv))).max() < 1e-12


def test_calibration_recovers_the_camera_and_its_errors():
    rng = np.random.default_rng(0); line = np.arange(8) * 0.12 - 0.42
    board = np.array([(x, y, 0.0) for y in line for x in line]); poses = []
    for a in (-45, -20, 0, 20, 45):
        for e in (-28, 0, 28):
            R = exp_so3([0, np.radians(a), 0]) @ exp_so3([np.radians(e), 0, 0])
            tilt = R @ exp_so3(np.radians(rng.uniform(-30, 30, 3)))
            from recon3d.se3 import log_so3
            poses.append(np.r_[log_so3(tilt), 0.7 * R[:, 2]])
    views = [seen(CAM, board @ exp_so3(p[:3]).T + p[3:]) for p in poses]
    views = [uv + rng.normal(0, 0.2, uv.shape) for uv in views]
    x, C = calibrate(board, views, [p + rng.normal(0, 0.02, 6) for p in poses])
    truth = np.r_[CAM.fx, CAM.fy, CAM.cx, CAM.cy, CAM.k]
    assert np.abs((x[:8] - truth) / (0.2 * np.sqrt(np.diag(C)[:8]))).max() < 4
    left = reprojection(x, board, views)
    assert np.isclose(np.sqrt(np.sum(left ** 2) / (len(left) - len(x))), 0.2, rtol=0.05)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test(); print("ok", name)
