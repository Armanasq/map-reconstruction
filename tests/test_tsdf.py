"""recon3d.voxels (Chapter 17) and recon3d.tsdf (Chapter 18)."""
import numpy as np
import pytest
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


def test_packed_keys_do_not_collide_silently():
    k = np.array([[1, 2, 3], [9, 2, 3], [-5, 7, 9]])
    assert np.array_equal(voxels.pack(k.astype(np.int32)), voxels.pack(k)) and len(set(voxels.pack(k.astype(np.int32)).tolist())) == 3
    edge = np.array([[(1 << 20) - 1, -(1 << 20), 0]]); assert np.array_equal(voxels.unpack(voxels.pack(edge)), edge)
    for bad, error in ((np.array([[0, 0, 1 << 20]]), ValueError), (np.array([[0, -(1 << 20) - 1, 0]]), ValueError), (np.array([[0.5, 1, 2]]), TypeError)):
        with pytest.raises(error):
            voxels.pack(bad)


def test_mesh_of_a_sheet_of_voxels_that_are_exactly_zero():
    # three layers of 10 x 10 voxels at +5, 0 and -5 cm: the surface is the plane through the centres of the middle layer
    k = np.stack(np.meshgrid(np.arange(10), np.arange(10), np.arange(3), indexing="ij"), -1).reshape(-1, 3)
    D = 0.05 * (1.0 - k[:, 2]); key = voxels.pack(k); lo, hi = np.array([0, 0]), np.array([9, 9])
    area = lambda V, T: 0.5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    for option in (True, False):
        V, T = tsdf.mesh(key, D, np.ones(len(k)), lo, hi, allow_degenerate=option)
        assert np.allclose(V[:, 2], 0.075) and np.isclose(area(V, T).sum(), 0.45 ** 2) and (option or area(V, T).min() > 1e-9)


def slanted(n, height, theta, seed=0, side=1.6):
    """Rays onto a floor at the given height, all at theta degrees from the vertical, from every side."""
    g = np.random.default_rng(seed); a = np.radians(theta); turn = g.uniform(0, 2 * np.pi, n)
    p = np.c_[g.uniform(-side / 2, side / 2, (n, 2)), np.full(n, height)]
    return p - 5 * np.c_[np.sin(a) * np.cos(turn), np.sin(a) * np.sin(turn), np.full(n, -np.cos(a))], p


def test_options_left_out_change_nothing_and_weight_one_is_the_mean():
    o, p = rays(5000); plain = tsdf.fuse(o, p)
    for a, b in zip(plain, tsdf.fuse(o, p, weight=np.ones(len(p)))):
        assert np.allclose(a, b, atol=1e-14)
    lo, hi = np.array([-20, -20]), np.array([20, 20]); V, T = tsdf.mesh(*plain, lo, hi); V1, T1 = tsdf.mesh(*plain, lo, hi, least=1)
    assert np.array_equal(T, T1) and np.array_equal(V, V1) and len(tsdf.mesh(*plain, lo, hi, least=plain[2].max() + 1)[1]) == 0


def test_slanted_returns_have_the_vote_of_section_18_2():
    # half exact and head on, half at 60 degrees and 2 cm too high: vote (1 + tan * mean(|cos| + |sin|)) / cos, times the weight
    found, k0 = {0: [], 1: [], 2: []}, (1 + np.tan(np.pi / 3) * 4 / np.pi) / 0.5
    for h in np.linspace(-0.025, 0.015, 5):
        (o1, p1), (o2, p2) = slanted(12_000, h, 0, 1), slanted(12_000, h + 0.02, 60, 2); o, p = np.r_[o1, o2], np.r_[p1, p2]
        c = tsdf.facing(o, p, np.tile([0, 0, -1.0], (len(p), 1))); assert np.allclose(c, np.repeat([1, 0.5], 12_000))
        for power in found:
            V, _ = tsdf.mesh(*tsdf.fuse(o, p, weight=c ** power), np.array([-10, -10]), np.array([10, 10])); found[power].append(np.median(V[:, 2]) - h)
    for power, z in found.items():
        k = k0 * 0.5 ** power; assert abs(np.mean(z) - 0.02 * k / (1 + k)) < 5e-4


def test_a_thin_wall_that_fades_behind_its_surface():
    n = 400; depth = (np.arange(n) + 0.5) * 0.005; far = n * 0.005; T, trunc, shelf = 0.05, 0.15, 0.05; D, W = np.zeros(n), np.zeros(n)
    for d in (tsdf.ramp(depth, 0.8, trunc), tsdf.ramp(far - depth, far - 0.8 - T, trunc)):
        s = ~np.isnan(d); w = tsdf.fade(d[s], trunc, shelf); D[s] = (W[s] * D[s] + w * d[s]) / np.maximum(W[s] + w, 1e-12); W[s] += w
    y = (shelf + np.sqrt(shelf ** 2 + 4 * T * (trunc - shelf))) / 2; back = far - tsdf.crossing(depth, D[::-1].copy(), W[::-1].copy())
    assert np.isclose(back[0] - tsdf.crossing(depth, D, W)[0], 2 * y - T, atol=0.004)
    assert np.allclose(tsdf.fade(np.array([0.2, -0.05, -0.10, -0.15]), 0.15, 0.05), [1, 1, 0.5, 0])


def test_fuse_with_a_shelf_and_bad_weights():
    o, p = rays(3000); key, D, W = tsdf.fuse(o, p, shelf=0.05); full, _, n = tsdf.fuse(o, p)
    i = np.searchsorted(full, key); assert np.array_equal(full[i], key) and (W <= n[i] + 1e-9).all() and np.isfinite(D).all()
    # one ray: what it says is not changed by what it counts
    k, d, _ = tsdf.updates(o[:1], p[:1]); key, D, W = tsdf.fuse(o[:1], p[:1], shelf=0.05); s = np.argsort(voxels.pack(k))
    assert np.allclose(D, d[s]) and np.allclose(W, tsdf.fade(d[s], 0.15, 0.05))
    assert np.array_equal(tsdf.fuse(o, p, weight=np.r_[np.ones(1000), np.zeros(2000)])[0], tsdf.fuse(o[:1000], p[:1000])[0])
    for bad in (np.full(len(p), np.nan), np.full(len(p), -1.0)):
        with pytest.raises(ValueError):
            tsdf.fuse(o, p, weight=bad)
    with pytest.raises(ValueError):
        tsdf.fade(0.0, 0.05, 0.05)


@pytest.mark.parametrize("theta", (75, 83, 86))
def test_a_floor_seen_at_a_grazing_angle_is_drawn_in_part(theta):
    out = []
    for h in (np.arange(10) + 0.5) / 10 * 0.05:
        try:
            V, T = tsdf.mesh(*tsdf.fuse(*slanted(6000, h, theta, 1)), np.array([-10, -10]), np.array([10, 10]))
        except ValueError:
            out.append(0.0); continue
        out.append(0.5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1).sum())
    assert abs(np.mean(out) - min(1, 6 * np.cos(np.radians(theta)))) < 0.05


def test_a_strip_narrower_than_a_voxel():
    """2 cm wide, seen from the front: one voxel wide and in its plane if it reaches into two columns of voxels, gone inside one (18.6)."""
    g = np.random.default_rng(0)
    for middle, wide in ((0.0, 0.05), (0.025, 0.0)):
        n = 40_000
        o = np.array([0, 0, 3.0]) + g.normal(0, 0.3, (n, 3)) * [1, 1, 0]
        p = np.c_[middle + g.uniform(-0.01, 0.01, n), g.uniform(-1, 1, n), np.full(n, 0.013)]
        u = p - o
        p += u * (g.normal(0, 0.01, n) / np.linalg.norm(u, axis=1))[:, None]
        v, f = tsdf.mesh(*tsdf.fuse(o, p), np.array([-20, -20]), np.array([20, 20]))
        t = v[f].reshape(-1, 3, 3)
        area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2
        assert abs(area / 1.95 - wide) < 0.005, (middle, area)
        if len(t):
            assert abs(np.median(t[:, :, 2]) - 0.013) < 0.002
