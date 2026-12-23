"""recon3d/stereo.py against scenes whose depth is known by construction (Chapter 34). No data needed, CPU only."""
import numpy as np

from recon3d import stereo as S
from recon3d.register import exp

K = np.array([[80.0, 0, 59.5], [0, 80.0, 39.5], [0, 0, 1]]); SHAPE = (80, 120)


def texture(x, y, seed=0):
    """A smooth random pattern on the plane, defined everywhere, so that it can be seen from any camera without interpolation."""
    g = np.random.default_rng(seed); f = g.normal(0, 3.0, (60, 2)); p = g.uniform(0, 2 * np.pi, 60)
    return 0.5 + 0.05 * np.sum(np.cos(f[:, 0] * x[..., None] + f[:, 1] * y[..., None] + p), -1)


def look(T, z0=5.0, tilt=0.0):
    """Image and true depth of the plane z = z0 + tilt x of the reference frame, seen by a camera with pose T (camera from reference)."""
    v, u = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    d = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T @ T[:3, :3]; c = -T[:3, :3].T @ T[:3, 3]
    n = np.array([-tilt, 0, 1.0]); lam = (z0 - c @ n) / (d @ n); X = c + lam[..., None] * d
    return texture(X[..., 0], X[..., 1]), (X @ T[:3, :3].T + T[:3, 3])[..., 2]

MOVES = [exp(np.array([0, 0.02, 0, -0.5, 0, 0.0])), exp(np.array([0.01, 0, 0, 0.5, 0.1, 0.0])), exp(np.array([0, 0, 0.02, 0, -0.5, 0.1]))]


def test_zncc_equals_the_correlation_coefficient_and_ignores_gain():
    a = np.random.default_rng(1).random((40, 40)); b = np.random.default_rng(2).random((40, 40))
    want = np.corrcoef(a[10:17, 20:27].ravel(), b[10:17, 20:27].ravel())[0, 1]
    assert abs(S.zncc(a, b)[13, 23] - want) < 1e-10 and np.allclose(S.zncc(a, 0.3 * a + 0.2), 1)
    assert np.all(S.zncc(np.full((20, 20), 0.5), a[:20, :20]) == 0)


def test_homography_is_the_way_through_the_point():
    T, z = MOVES[1], 7.0; u = np.array([30.0, 50.0, 1.0]); X = z * np.linalg.inv(K) @ u
    Y = K @ (T[:3, :3] @ X + T[:3, 3]); q = S.plane_homography(K, K, T, z) @ u
    assert np.allclose(q / q[2], Y / Y[2])


def test_sweep_finds_a_plane_between_two_planes_of_the_sweep():
    ref, true = look(np.eye(4), 5.2); zs = S.plane_depths(48, 2, 40)
    depth, score = S.pick(zs, S.sweep(ref, K, [(look(T, 5.2)[0], K, T) for T in MOVES], zs))
    m = np.zeros(SHAPE, bool); m[12:-12, 16:-16] = True; e = np.abs(depth / true - 1)[m]
    assert np.isfinite(e).mean() > 0.98 and np.nanmedian(e) < 0.005 and np.min(np.abs(zs - 5.2)) / 5.2 > 0.01


def test_exact_depths_pass_the_round_trip_and_scaled_ones_do_not():
    poses = [np.eye(4)] + MOVES; views = [(look(T, tilt=0.2)[1], K, T) for T in poses]
    near = [[j for j in range(4) if j != i] for i in range(4)]
    P, masks = S.fuse(views, near)
    assert masks[0][12:-12, 16:-16].mean() > 0.99 and np.abs(P[:, 2] - 5 - 0.2 * P[:, 0]).max() < 1e-9
    wrong = [(1.05 * views[0][0], K, poses[0])] + views[1:]
    assert not S.fuse(wrong, near)[1][0].any()


def test_shrink_keeps_the_ray_of_a_block():
    """The centre of a 4 x 4 block of pixels must keep its direction."""
    g, k = S.shrink(np.zeros((80, 120)), K, 4); block = np.array([4 * 7 + 1.5, 4 * 3 + 1.5, 1])
    a, b = np.linalg.inv(K) @ block, np.linalg.inv(k) @ np.array([7, 3, 1.0])
    assert g.shape == (20, 30) and np.allclose(a, b)


def test_depth_error_by_hand():
    assert np.isclose(S.depth_error(10, 500, 1.0), 0.2) and np.isclose(S.depth_error(20, 500, 1.0), 0.8)
