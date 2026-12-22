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
