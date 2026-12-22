"""recon3d.voxels (Chapter 17) and recon3d.tsdf (Chapter 18)."""
import numpy as np
from labs.ch15 import accumulate as A
from labs.ch17 import carve
from labs.ch18 import fusion as F
from recon3d import tsdf, voxels


def rays(n, seed=0):
    g = np.random.default_rng(seed); o = np.c_[g.uniform(-1, 1, (n, 2)), np.full(n, 3.0)]
    p = np.c_[g.uniform(-1, 1, (n, 2)), np.full(n, 0.013)]
    return o, p


def test_voxels_agree_with_the_lab():
    k = np.random.default_rng(1).integers(-7000, 7000, (1000, 3))
    assert np.array_equal(voxels.unpack(voxels.pack(k)), k) and np.array_equal(voxels.pack(k), A.pack(k))
    for a, b in zip(voxels.ray_keys(*rays(500), 0.1), carve.ray_keys(*rays(500), 0.1)):
        assert np.array_equal(a, b)


def test_one_row_by_hand():
    depth = (np.arange(20) + 0.5) * 0.05; D, W = np.zeros(20), np.zeros(20)
    for r in (0.61, 0.65, 0.60):
        tsdf.add(D, W, tsdf.ramp(depth, r, 0.15))
    assert np.allclose(tsdf.crossing(depth, D, W), 0.62)


def test_thin_wall_from_both_sides_grows_to_two_bands_minus_its_thickness():
    n = 400; depth = (np.arange(n) + 0.5) * 0.005; far = n * 0.005; D, W = np.zeros(n), np.zeros(n)
    tsdf.add(D, W, tsdf.ramp(depth, 0.8, 0.15)); tsdf.add(D, W, tsdf.ramp(far - depth, far - 0.9, 0.15))
    back = far - tsdf.crossing(depth, D[::-1].copy(), W[::-1].copy())
    assert np.isclose(back[0] - tsdf.crossing(depth, D, W)[0], 0.20, atol=0.01)


def test_updates_fusion_and_mesh_agree_with_the_lab():
    o, p = rays(20_000)
    for kind in ("proj", "euclid"):
        for a, b in zip(tsdf.updates(o, p, kind=kind), F.updates(o, p, kind)):
            assert np.allclose(a, b, atol=1e-12)
        key, D, W = tsdf.fuse(o, p, kind=kind)
    key, D, W = tsdf.fuse(o, p); lo, hi = np.array([-20, -20]), np.array([20, 20])
    V, T = tsdf.mesh(key, D, W, lo, hi); _, T2 = F.mesh(key, D, W, lo, hi)
    assert len(T) == len(T2) and np.abs(np.median(V[:, 2]) - 0.013) < 1e-3
