"""Chapters 35 and 36: rendering, its derivatives, and the scores, each against an
answer from elsewhere."""

import numpy as np
import pytest
from scipy.integrate import quad

from recon3d import render as R


def test_weights_by_hand_and_slab():
    sigma = np.array([[0.0, np.log(2), 100.0]])
    w, T = R.weights(sigma, np.ones((1, 3)))
    np.testing.assert_allclose(w[0], [0, 0.5, 0.5], atol=1e-15)
    edges = np.linspace(0, 3, 1921)  # edges on the faces of the slab from 1 to 2 m
    middle = (edges[1:] + edges[:-1]) / 2
    sigma = np.where((middle > 1) & (middle < 2), 2.0, 0.0)
    depth, w, _ = R.composite(sigma, middle[:, None], np.diff(edges))
    A = 1 - np.exp(-2)
    assert abs(w.sum() - A) < 1e-13
    assert abs(depth[0] / w.sum() - (1.5 - np.exp(-2) / A)) < 1e-6


def test_composite_against_an_integral():
    density = lambda t: 3 * np.exp(-0.5 * ((t - 2) / 0.4) ** 2)
    shade = lambda t: 0.5 + 0.4 * np.sin(3 * t)
    light = lambda t: np.exp(-quad(density, 0, t)[0])
    exact = quad(lambda t: light(t) * density(t) * shade(t), 0, 4)[0] + light(4) * 0.9
    t = (np.arange(1000) + 0.5) * 0.004
    C, _, _ = R.composite(density(t), shade(t)[:, None], np.full(1000, 0.004), 0.9)
    assert abs(C[0] - exact) < 1e-5


def test_composite_back():
    rng = np.random.default_rng(0)
    sigma, delta = 2 * rng.random((3, 12)), 0.4 * rng.random((3, 12))
    colour, wanted = rng.random((3, 12, 3)), rng.random((3, 3))
    loss = lambda s, c: ((R.composite(s, c, delta, 0.3)[0] - wanted) ** 2).sum()
    C, w, T = R.composite(sigma, colour, delta, 0.3)
    g_s, g_c = R.composite_back(2 * (C - wanted), colour, delta, w, T, 0.3)
    np.testing.assert_allclose(
        g_s, R.by_differences(lambda s: loss(s, colour), sigma), atol=1e-8
    )
    np.testing.assert_allclose(
        g_c, R.by_differences(lambda c: loss(sigma, c), colour), atol=1e-8
    )


def test_resample_follows_the_weights():
    edges, w = np.linspace(0, 1, 9)[None], np.array([[0, 0, 1, 3, 0, 0, 0, 4.0]]) / 8
    x = R.resample(edges, w, 200_000, np.random.default_rng(1))[0]
    share = np.histogram(x, edges[0])[0] / len(x)
    np.testing.assert_allclose(share, w[0], atol=5 * np.sqrt(0.25 / len(x)))


def test_reading_is_linear_interpolation():
    from scipy.interpolate import RegularGridInterpolator

    rng = np.random.default_rng(2)
    stored = rng.random((5, 6, 7))
    x = rng.random((200, 3)) * [4, 5, 6]
    theirs = RegularGridInterpolator([np.arange(n) for n in stored.shape], stored)(x)
    np.testing.assert_allclose(
        R.reading(x, stored.shape) @ stored.ravel(), theirs, atol=1e-6
    )


def test_field_back_through_a_ray():
    rng = np.random.default_rng(3)
    field = R.Field([0, 0, 0], [2, 2, 2], 0.5)
    field.raw = rng.normal(0, 1, field.raw.shape)
    o = np.array([[0.3, 0.4, -1.0], [1.7, 0.2, -1.0]])
    d = np.array([[0.1, 0.2, 1.0], [-0.3, 0.3, 1.0]])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    edges, wanted = R.bins(*R.span(o, d, field.lo, field.hi), 9), rng.random((2, 3))

    def loss(raw):
        field.raw = raw
        return ((R.march(field, o, d, edges)[0] - wanted) ** 2).sum()

    raw = field.raw.copy()
    C, w, T, _, memo = R.march(field, o, d, edges)
    g = R.march_back(field, 2 * (C - wanted), w, T, memo)
    np.testing.assert_allclose(g, R.by_differences(loss, raw, 1e-4), atol=2e-5)


def test_depths():
    edges = np.linspace(0, 3, 7)[None]
    _, w, T = R.composite(np.full((1, 6), 0.7), np.zeros((1, 6, 1)), np.diff(edges))
    assert abs(R.half_depth(T, edges)[0] - np.log(2) / 0.7) < 1e-12
    assert np.isnan(R.half_depth(np.ones((1, 7)), edges)[0])
    w = np.array(
        [[0.5, 0, 0.5]]
    )  # half at 2 m, half at 4 m: the mean lies where nothing is
    assert R.mean_depth(w, np.array([[2.0, 3, 4]]))[0] == 3


def test_return_loss():
    rng = np.random.default_rng(4)
    sigma, delta = 2 * rng.random((3, 12)), np.full((3, 12), 0.25)
    middle, r = np.cumsum(delta, 1) - 0.125, np.array([1.0, 0.8, 2.5])
    loss, g = R.return_loss(sigma, delta, middle, r, 0.3)
    w, _ = R.weights(sigma, delta)  # the chance to stop in the window, summed directly
    p = (w * (np.abs(middle - r[:, None]) <= 0.3)).sum(1)
    assert abs(loss + np.log(p).mean()) < 1e-12
    f = lambda s: R.return_loss(s, delta, middle, r, 0.3)[0]
    np.testing.assert_allclose(g, R.by_differences(f, sigma), atol=1e-8)


def test_scores_against_scikit_image():
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    rng = np.random.default_rng(5)
    a = rng.random((40, 50, 3))
    b = (a + rng.normal(0, 0.1, a.shape)).clip(0, 1)
    theirs = structural_similarity(
        a,
        b,
        channel_axis=2,
        data_range=1.0,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=True,
    )
    assert abs(R.ssim(a, b) - theirs) < 1e-12
    assert abs(R.psnr(a, b) - peak_signal_noise_ratio(a, b, data_range=1.0)) < 1e-10


def some_clouds(seed=4, n=12):
    rng = np.random.default_rng(seed)
    K = np.array([[40.0, 0, 12], [0, 40, 10], [0, 0, 1]])
    T = np.eye(4)
    q, _ = np.linalg.qr(np.eye(3) + 0.1 * rng.normal(size=(3, 3)))
    T[:3, :3], T[:3, 3] = q * np.sign(np.diag(q))[:, None], (0.1, -0.2, 0.3)
    mean = np.column_stack([rng.uniform(-1, 1, (n, 2)), rng.uniform(3, 5, n)])
    cloud = [
        mean,
        rng.normal(0, 0.25, (n, 3, 3)),
        rng.uniform(0.2, 0.9, n),
        rng.random((n, 3)),
    ]
    return cloud, T, K, rng.random((20 * 24, 3))


def test_project_against_thrown_points():
    rng = np.random.default_rng(6)
    K = np.array([[500.0, 0, 0], [0, 500, 0], [0, 0, 1]])
    _, S, z, _ = R.project(np.array([[0, 0, 5.0]]), 0.1 * np.eye(3)[None], np.eye(4), K)
    np.testing.assert_allclose(S[0], 100.3 * np.eye(2), atol=1e-10)
    at, A = np.array([1.5, -0.8, 6.0]), 0.01 * rng.normal(size=(3, 3))
    uv, S, _, _ = R.project(at[None], A[None], np.eye(4), K)
    p = at + rng.standard_normal((400_000, 3)) @ A.T
    pixel = 500 * p[:, :2] / p[:, 2:]
    np.testing.assert_allclose(
        S[0] - R.DILATION * np.eye(2), np.cov(pixel.T), rtol=0.02, atol=0.02
    )
    np.testing.assert_allclose(uv[0], pixel.mean(0), atol=0.02)


def test_splat_against_a_slow_painter():
    (mean, shape, opacity, colour), T, K, _ = some_clouds()
    C, left, _ = R.splat(mean, shape, opacity, colour, T, K, (20, 24), 0.2)
    uv, S, z, _ = R.project(mean, shape, T, K)
    v, u = np.mgrid[:20, :24]
    slow = np.full((20, 24, 3), 0.2)
    for k in np.argsort(-z):  # farthest first, each laid over the rest
        e = np.stack([u, v], -1) - uv[k]
        a = opacity[k] * np.exp(
            -0.5 * np.einsum("...i,ij,...j", e, np.linalg.inv(S[k]), e)
        )
        a = np.where(a >= R.CUT, a, 0)[..., None]
        slow = a * colour[k] + (1 - a) * slow
    np.testing.assert_allclose(C.reshape(slow.shape), slow, atol=1e-12)


@pytest.mark.parametrize("part", range(4))
def test_splat_back(part):
    cloud, T, K, wanted = some_clouds()
    C, left, memo = R.splat(*cloud, T, K, (20, 24), 0.2)
    g = R.splat_back(2 * (C - wanted), cloud[2], cloud[3], left, memo, 0.2)[part]

    def loss(x):
        c = [*cloud[:part], x, *cloud[part + 1 :]]
        return ((R.splat(*c, T, K, (20, 24), 0.2)[0] - wanted) ** 2).sum()

    np.testing.assert_allclose(g, R.by_differences(loss, cloud[part]), atol=1e-6)
