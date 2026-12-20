import numpy as np
import pytest

from labs.ch35 import nvs


def test_psnr_of_a_known_error():
    a = np.zeros((4, 4, 3)); b = a + 0.1                       # MSE 0.01 -> 20 dB
    assert abs(nvs.psnr(a, b) - 20.0) < 1e-12


def test_ssim_matches_skimage():
    sk = pytest.importorskip("skimage.metrics")
    g = np.random.default_rng(0); a = g.random((40, 50, 3)); b = np.clip(a + 0.1 * g.normal(size=a.shape), 0, 1)
    ref = sk.structural_similarity(a, b, gaussian_weights=True, sigma=1.5, use_sample_covariance=True, data_range=1.0, channel_axis=2)
    assert abs(nvs.ssim(a, b) - ref) < 1e-9


def test_umeyama_with_scale():
    g = np.random.default_rng(2); X = g.normal(size=(20, 3)); R = np.array([[0, 1.0, 0], [1.0, 0, 0], [0, 0, -1.0]])
    s, Re, t = nvs.umeyama(X, 10.5 * X @ R.T + 3.0)
    assert abs(s - 10.5) < 1e-12 and np.abs(Re - R).max() < 1e-12 and np.abs(t - 3.0).max() < 1e-12


def test_volume_rendering_of_a_constant_slab():
    pytest.importorskip("torch")
    from labs.ch35 import nerf
    assert nerf.n1_check()["PASS"]
