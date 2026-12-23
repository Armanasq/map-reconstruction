"""Chapter 37: the occlusion test on a map with one point per 5 cm voxel (known answers by similar triangles)."""
import numpy as np
import pytest

from labs.ch37 import colour as C
from recon3d.camera import Fisheye

CAM = Fisheye(697.5, 697.6, 720.0, 540.0, [-0.04, 0.0, 0.0, 0.0])
VOX = 0.05


def _scene(z):
    """A 1 x 1 m square with a point every 5 cm at range z, a wall 5 m behind it, and which wall points it hides."""
    g = np.arange(-2, 2 + 1e-9, 0.02) * (z + 5) / z / 2; X, Y = np.meshgrid(g, g); wall = np.c_[X.ravel(), Y.ravel(), np.full(X.size, z + 5)]
    b = np.arange(-10, 11) * VOX; X, Y = np.meshgrid(b, b); sq = np.c_[X.ravel(), Y.ravel(), np.full(X.size, z)]
    return np.vstack([wall, sq]), len(wall), np.abs(wall[:, :2] * z / (z + 5)).max(1)


def _kept(P, n, vox):
    m = np.zeros(len(P), bool); m[C.visible(CAM, P, True, vox)[0]] = True; return m[:n]


def _criterion(z, vox):
    """The lab's C2: at most 1 % of the hidden points kept, at least 99 % of the others."""
    P, n, a = _scene(z); k = _kept(P, n, vox); hid = a <= 0.5
    return k[hid].mean() <= 0.01 and k[~hid].mean() >= 0.99, k[hid].mean()


@pytest.mark.parametrize("z", [2.0, 5.0, 7.0])
def test_cells_leak_and_closed_image_does_not(z):
    pytest.importorskip("numba")
    ok, leak = _criterion(z, None); assert not ok and leak > 0.2          # the published rule at the map's spacing
    ok, leak = _criterion(z, VOX); assert ok, leak


def test_plane_does_not_hide_itself():
    pytest.importorskip("numba")
    rng = np.random.default_rng(0); n = 400_000
    G = np.c_[rng.uniform(-3, 3, n), np.full(n, 1.5), rng.uniform(2, 29, n)]; G = G[np.unique(np.floor(G / VOX), axis=0, return_index=True)[1]]
    seen = len(C.visible(CAM, G, False)[0])
    assert len(C.visible(CAM, G, True, VOX)[0]) >= 0.99 * seen and len(C.visible(CAM, G, True)[0]) < 0.9 * seen


def test_default_is_the_published_rule():
    """Cells of 4 x 4 pixels, computed here point by point."""
    P, _, _ = _scene(5.0); P = P[::7]; uv = CAM.project(P); d = np.linalg.norm(P, axis=1); near = {}
    key = [(int(v // 4), int(u // 4)) for u, v in uv]
    for q, r in zip(key, d):
        near[q] = min(near.get(q, np.inf), r)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < CAM.w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < CAM.h - 1)
    want = [i for i, q in enumerate(key) if inside[i] and d[i] <= near[q] + max(0.10, 0.02 * d[i])]
    assert np.array_equal(C.visible(CAM, P, True)[0], want)
