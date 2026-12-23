"""Fisheye cameras of the Oxford Spires rig (Chapter 7): the equidistant model of Kalibr, also called Kannala-Brandt
and OPENCV_FISHEYE in COLMAP.

A ray at angle theta from the optical axis lands at distance f * theta_d from the principal point, with
theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8). A pinhole would put it at f tan(theta).
"""
import numpy as np


class Fisheye:
    def __init__(self, fx, fy, cx, cy, k, w=1440, h=1080):
        self.fx, self.fy, self.cx, self.cy, self.k, self.w, self.h = fx, fy, cx, cy, np.asarray(k, float), w, h

    @classmethod
    def from_yaml(cls, path):
        import yaml
        with open(path) as fh:
            d = yaml.safe_load(fh)
        K = d["camera_matrix"]["data"]
        if d["distortion_model"] != "equidistant":
            raise ValueError(f"{path}: distortion model {d['distortion_model']!r}, this class is the equidistant one")
        return cls(K[0], K[4], K[2], K[5], d["distortion_coefficients"]["data"], d["image_width"], d["image_height"])

    def with_k(self, k):
        return Fisheye(self.fx, self.fy, self.cx, self.cy, k, self.w, self.h)

    def theta_d(self, t):
        t2 = t * t; k1, k2, k3, k4 = self.k
        return t * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def project(self, P):
        """Camera-frame points (N, 3) -> pixels (N, 2). Points behind the camera are projected too (theta > 90 deg)."""
        P = np.asarray(P, float); rho = np.hypot(P[:, 0], P[:, 1]); t = np.arctan2(rho, P[:, 2]); td = self.theta_d(t)
        s = np.where(rho > 0, td / np.where(rho > 0, rho, 1), 0.0)
        return np.c_[self.fx * s * P[:, 0] + self.cx, self.fy * s * P[:, 1] + self.cy]

    def unproject(self, uv, iters=20, nan_outside=False):
        """Pixels (N, 2) -> unit rays (N, 3), by Newton's method on theta_d(theta) = |m|.

        A pixel farther out than the largest theta_d of the polynomial has no ray: Newton's method then stops anywhere and
        the result is meaningless. nan_outside=True marks such rays NaN. Every pixel of the rig's images has a ray with
        the published coefficients; with k1 lowered by 0.03 (Chapter 7's scan) the corners do not."""
        uv = np.asarray(uv, float); mx, my = (uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy
        td = np.hypot(mx, my); t = td.copy(); k1, k2, k3, k4 = self.k
        for _ in range(iters):
            t2 = t * t
            f = self.theta_d(t) - td; df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
            t = t - f / df
        if nan_outside:
            t = np.where((np.abs(self.theta_d(t) - td) < 1e-9) & (t >= 0) & (t <= np.pi), t, np.nan)
        s = np.where(td > 0, np.sin(t) / np.where(td > 0, td, 1), 0.0)
        return np.c_[s * mx, s * my, np.cos(t)]

    def pinhole_map(self, f, w, h):
        """Source pixel coordinates (h, w, 2) for an undistorted pinhole image of focal length f, centred."""
        u, v = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
        return self.project(np.c_[u.ravel() / f, v.ravel() / f, np.ones(u.size)]).reshape(h, w, 2)


def image_array(jpeg):
    """The bytes of an image file -> (h, w, 3) numbers from 0 to 255."""
    import io
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"), dtype=np.float64)


def bilinear(image, uv):
    """The image, (h, w) or (h, w, 3), at the pixel positions uv (n, 2), column first. NaN outside the pixel centres."""
    h, w = image.shape[:2]
    u, v = uv[:, 0], uv[:, 1]
    inside = (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    a = np.clip(np.floor(np.where(inside, u, 0)).astype(int), 0, w - 2)
    b = np.clip(np.floor(np.where(inside, v, 0)).astype(int), 0, h - 2)
    s, t = np.where(inside, u - a, np.nan), np.where(inside, v - b, np.nan)
    if image.ndim == 3:
        s, t = s[:, None], t[:, None]
    top = (1 - s) * image[b, a] + s * image[b, a + 1]
    low = (1 - s) * image[b + 1, a] + s * image[b + 1, a + 1]
    return (1 - t) * top + t * low


def undistort(image, camera, f, w, h):
    """The view of a pinhole of focal length f, w by h pixels, with the same centre and axis as the camera."""
    at = camera.pinhole_map(f, w, h).reshape(-1, 2)
    return bilinear(image, at).reshape((h, w) + image.shape[2:])


def colmap_cams(path):
    """One Fisheye for each camera of the dataset's transforms_colmap.json, as recorded: its pixels count from the corner."""
    import json
    with open(path) as fh:
        frames = json.load(fh)["frames"]
    cameras = {}
    for f in frames:
        c = int(f["file_path"].split("_cam")[1][0])
        cameras.setdefault(c, Fisheye(f["fl_x"], f["fl_y"], f["cx"], f["cy"], [f["k1"], f["k2"], f["k3"], f["k4"]], f["w"], f["h"]))
    return cameras


def off_line(uv):
    """Signed distance (px) of each pixel (n, 2) from the straight line that fits them best."""
    c = uv - uv.mean(axis=0)
    return c @ np.linalg.svd(c, full_matrices=False)[2][-1]


def off_plane(rays):
    """Signed sine of the angle of each unit ray (n, 3) from the plane through the camera's centre that fits them best."""
    return rays @ np.linalg.svd(rays, full_matrices=False)[2][-1]


def last_angle(k):
    """The angle (rad) at which theta_d stops growing, or infinity: beyond it the model has no inverse."""
    k1, k2, k3, k4 = k
    root = np.roots([9 * k4, 7 * k3, 5 * k2, 3 * k1, 1.0])
    real = root[np.abs(root.imag) < 1e-12].real
    return float(np.sqrt(real[real > 0].min())) if (real > 0).any() else np.inf


def seen(camera, P):
    """Pixels (n, 2) of the camera-frame points P, NaN for those that no pixel records."""
    uv = camera.project(P)
    angle = np.arctan2(np.hypot(P[:, 0], P[:, 1]), P[:, 2])
    ok = angle < min(last_angle(camera.k), np.pi)
    ok &= (uv > -0.5).all(axis=1) & (uv[:, 0] < camera.w - 0.5) & (uv[:, 1] < camera.h - 0.5)
    return np.where(ok[:, None], uv, np.nan)


def reprojection(x, board, views, w=1440, h=1080):
    """Predicted minus measured pixels. x: fx, fy, cx, cy, k1..k4, then turn and place (6) of the board in each view."""
    from .se3 import exp_so3
    camera = Fisheye(*x[:4], x[4:8], w, h)
    out = []
    for pose, uv in zip(x[8:].reshape(-1, 6), views):
        ok = np.isfinite(uv[:, 0])
        P = board[ok] @ exp_so3(pose[:3]).T + pose[3:]
        out.append(camera.project(P) - uv[ok])
    return np.concatenate(out).ravel()


def calibrate(board, views, poses, start=(600.0, 600.0, 720.0, 540.0, 0.0, 0.0, 0.0, 0.0)):
    """Intrinsics and board poses that make the reprojection error smallest.

    board (n, 3): the target's corners; views: one (n, 2) of measured pixels each, NaN where a corner was not seen;
    poses (m, 6): a rough turn (rotation vector) and place of the board in the camera's axes for each view.
    Returns the solution x of `reprojection` and its covariance for errors of one pixel."""
    from scipy.optimize import least_squares
    fit = least_squares(reprojection, np.r_[start, np.ravel(poses)], args=(board, views), x_scale="jac")
    return fit.x, np.linalg.inv(fit.jac.T @ fit.jac)
