"""Dense depth from posed pinhole images by plane sweeping, and the fusion of depth maps.
Written in Chapter 34; numpy and scipy only.

Images are grey, float, (h, w). K is the 3 x 3 calibration with the centre of the first
pixel at (0, 0). A pose T is 4 x 4 "camera from world", and T_src_ref = T_src inv(T_ref).
Depth is z along the optical axis of the reference image, in metres, NaN where unknown.
"""
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, uniform_filter

from recon3d import spires as SP
from recon3d.multiview import camera_pose, similarity


# ---------------------------------------------------------------- comparing windows (34.1)
def zncc(a, b, window=7, least_std=0.002):
    """Correlation of the windows around every pixel of a and b, blind to brightness and
    contrast. Windows with less contrast than least_std (images run from 0 to 1) score 0."""
    mean = lambda x: uniform_filter(x, window)
    ma, mb = mean(a), mean(b)
    va, vb = mean(a * a) - ma**2, mean(b * b) - mb**2
    flat = (va < least_std**2) | (vb < least_std**2)
    return np.where(flat, 0, (mean(a * b) - ma * mb) / np.sqrt(np.where(flat, 1, va * vb)))


# ---------------------------------------------------------------- the sweep (34.1)
def plane_depths(n, near=1.0, far=100.0):
    """n depths from near to far in equal steps of 1/z, which are equal steps in pixels."""
    return 1 / np.linspace(1 / near, 1 / far, n)


def plane_homography(K_ref, K_src, T_src_ref, z):
    """3 x 3 map from reference pixels to source pixels for points at depth z."""
    M = T_src_ref[:3, :3].copy()
    M[:, 2] += T_src_ref[:3, 3] / z
    return K_src @ M @ np.linalg.inv(K_ref)


def warp(src, H, shape):
    """The source image read where H sends each pixel of an image of this shape; NaN
    outside the source or behind its camera."""
    v, u = np.mgrid[0 : shape[0], 0 : shape[1]]
    x, y, w = np.einsum("ij,jhw->ihw", H, np.stack([u, v, np.ones_like(u)]).astype(float))
    ahead = w > 1e-9
    w = np.where(ahead, w, 1)
    out = map_coordinates(src, [y / w, x / w], order=1, mode="constant", cval=np.nan)
    return np.where(ahead, out, np.nan)


def sweep(ref, K_ref, sources, zs, window=7, best=2, compare=zncc):
    """Score (planes, h, w) of every depth at every pixel: the mean of the `best` highest
    scores over the sources, which are triples (image, K, T_src_ref). A window that leaves
    a source scores -1 there."""
    volume = np.empty((len(zs), *ref.shape), np.float32)
    for k, z in enumerate(zs):
        scores = []
        for src, K, T in sources:
            view = warp(src, plane_homography(K_ref, K, T, z), ref.shape)
            seen = np.isfinite(view)
            whole = uniform_filter(seen.astype(float), window) > 0.999
            s = compare(ref, np.where(seen, view, 0), window)
            scores.append(np.where(whole, s, -1))
        volume[k] = np.sort(scores, axis=0)[-best:].mean(0)
    return volume


def pick(zs, volume, least=0.5):
    """Depth and score of the best plane, moved between planes by a parabola through its
    two neighbours in 1/z. NaN where the best score is below `least`."""
    k = volume.argmax(0)
    inside = np.clip(k, 1, len(zs) - 2)
    at = lambda i: np.take_along_axis(volume, i[None], 0)[0].astype(float)
    a, s, c = at(inside - 1), at(inside), at(inside + 1)
    bend = a - 2 * s + c
    peak = (k == inside) & (bend < 0)
    step = np.where(peak, (a - c) / (2 * np.where(peak, bend, 1)), 0)
    inv = 1 / zs[k] + step * (1 / zs[1] - 1 / zs[0])
    score = volume.max(0)
    return np.where(score >= least, 1 / inv, np.nan), score


def depth_error(z, focal, baseline, pixels=1.0):
    """Standard deviation of depth when the match is off by `pixels` along the epipolar
    line and the baseline lies across the view."""
    return z**2 * pixels / (focal * baseline)


# ---------------------------------------------------------------- fusion (34.2)
def points_of(depth, K):
    """Camera-frame points (h, w, 3) of a depth map."""
    v, u = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
    return np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T * depth[..., None]


def project(K, X):
    """Pixels (..., 2) and depth of camera-frame points."""
    z = np.where(X[..., 2] > 1e-9, X[..., 2], np.nan)
    return (X @ K.T)[..., :2] / z[..., None], z


def round_trip(depth, K, other, K_other, T_other_ref, pixels=2.0, share=0.01):
    """True where a pixel, sent to the other image by its depth and back by the depth
    found there, returns within `pixels` and with a depth within `share`."""
    X = points_of(depth, K)
    uv, _ = project(K_other, X @ T_other_ref[:3, :3].T + T_other_ref[:3, 3])
    h, w = other.shape
    ok = np.isfinite(uv).all(-1)
    c = np.where(ok, np.round(np.where(ok, uv[..., 0], 0)), -1).astype(int)
    r = np.where(ok, np.round(np.where(ok, uv[..., 1], 0)), -1).astype(int)
    ok &= (c >= 0) & (c < w) & (r >= 0) & (r < h)
    c, r = np.where(ok, c, 0), np.where(ok, r, 0)
    there = points_of(other, K_other)[r, c]
    R, t = T_other_ref[:3, :3], T_other_ref[:3, 3]
    back, z = project(K, (there - t) @ R)
    v, u = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
    with np.errstate(invalid="ignore"):
        near = np.hypot(back[..., 0] - u, back[..., 1] - v) < pixels
        return ok & near & (np.abs(z - depth) < share * depth)


def fuse(views, neighbours, least=2, **limits):
    """Points in the world that at least `least` neighbours confirm. views is a list of
    (depth, K, T_cam_world), neighbours[i] the indices to ask about view i. Returns the
    points and, for each view, the mask of the pixels they came from."""
    points, masks = [], []
    for (depth, K, T), near in zip(views, neighbours):
        votes = np.zeros(depth.shape, int)
        for j in near:
            other, Kj, Tj = views[j]
            votes += round_trip(depth, K, other, Kj, Tj @ np.linalg.inv(T), **limits)
        keep = votes >= least
        points.append((points_of(depth, K)[keep] - T[:3, 3]) @ T[:3, :3])
        masks.append(keep)
    return np.concatenate(points), masks


# ---------------------------------------------------------------- the benchmark's images
def benchmark_views(root):
    """The undistorted images of the dataset's novel-view benchmark: dictionaries with path,
    time t, camera cam, K and c2w, the camera-to-world pose in the file's own frame."""
    text = (Path(root) / "transforms_train_eval.json").read_text()
    out = []
    for f in json.loads(text)["frames"]:
        path = f["file_path"]
        K = [[f["fl_x"], 0, f["cx"] - 0.5], [0, f["fl_y"], f["cy"] - 0.5], [0, 0, 1]]
        out.append(dict(
            path=Path(root) / path,
            t=float(re.search(r"_(\d+\.\d+)\.jpg", path)[1]),
            cam=int(re.search(r"cam(\d)", path)[1]),
            K=np.array(K, float),
            c2w=np.array(f["transform_matrix"]) @ np.diag([1.0, -1, -1, 1]),
        ))
    return sorted(out, key=lambda f: str(f["path"]))


def metric_poses(views, ts, T_world_base):
    """Camera-from-world poses (n, 4, 4) in metres: the file's poses moved by the
    similarity that brings their centres to the reference trajectory. Also its scale and
    the RMS distance that remains."""
    ref = np.array([camera_pose(f["cam"], f["t"], ts, T_world_base) for f in views])
    ok = np.isfinite(ref[:, 0, 0])
    G = -np.einsum("nji,nj->ni", ref[:, :3, :3], ref[:, :3, 3])
    C = np.array([f["c2w"][:3, 3] for f in views])
    s, R, t = similarity(C[ok], G[ok])
    T = np.tile(np.eye(4), (len(views), 1, 1))
    for M, f, c in zip(T, views, s * C @ R.T + t):
        M[:3, :3] = (R @ f["c2w"][:3, :3]).T
        M[:3, 3] = -M[:3, :3] @ c
    rms = np.sqrt(np.mean(np.sum((s * C[ok] @ R.T + t - G[ok]) ** 2, 1)))
    return T, s, float(rms)


def shrink(gray, K, factor):
    """The image averaged over blocks of factor x factor pixels, and its calibration."""
    h, w = (n // factor for n in gray.shape)
    blocks = gray[: h * factor, : w * factor].reshape(h, factor, w, factor)
    K = K.copy()
    K[:2, 2] += 0.5
    K[:2] /= factor
    K[:2, 2] -= 0.5
    return blocks.mean((1, 3)), K


def load_view(f, factor=1):
    """Grey image from 0 to 1 and calibration of a benchmark view, reduced by factor."""
    gray = np.asarray(Image.open(f["path"]).convert("L"), float) / 255
    return shrink(gray, f["K"], factor)
