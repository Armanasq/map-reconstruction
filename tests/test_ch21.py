import numpy as np
import labs.ch21.em as E


def mixture(rng, nv=2000, per=30, mu=0.013, sigma=0.01, pi=0.8):
    inv = np.repeat(np.arange(nv), per); good = rng.random(len(inv)) < pi
    d = np.where(good, mu + rng.normal(0, sigma, len(inv)), rng.uniform(-E.T, E.T, len(inv)))
    return inv, d, nv


def test_gauss_is_the_per_voxel_mean():
    inv = np.array([0, 0, 1, 2, 2, 2]); d = np.array([0.01, 0.03, -0.02, 0.0, 0.03, 0.06])
    assert np.allclose(E.gauss(inv, d, 3), [0.02, -0.02, 0.03], atol=1e-15)


def test_em_recovers_a_shared_mixture_and_never_falls():
    rng = np.random.default_rng(21); inv, d, nv = mixture(rng)
    r = E.em_mix(inv, d, nv, E.gauss(inv, d, nv))
    assert abs(r["sigma"] - 0.01) < 0.001 and abs(r["pi"] - 0.8) < 0.02
    assert abs(np.median(r["mu"]) - 0.013) < 0.001
    ll = np.array(r["ll"]); assert np.all(np.diff(ll) >= -1e-9 * np.abs(ll[1:]))


def test_mixture_likelihood_is_unbounded_when_a_mean_sits_on_a_distance():
    # Section 21.3: with mu_v on one of its distances, that term grows like -log sigma while the others stay bounded
    # by the uniform part, so the likelihood has no maximum in sigma. (EM need not go there: on this data it stops at
    # a local maximum; the course's first smoke run did go there.)
    rng = np.random.default_rng(22); inv, d, nv = mixture(rng, nv=200, per=3); mu = d[::3].copy(); pi = 0.8

    def ll(sigma):
        lg = np.log(pi) - 0.5 * np.log(2 * np.pi * sigma ** 2) - 0.5 * (d - mu[inv]) ** 2 / sigma ** 2
        return np.logaddexp(lg, np.log1p(-pi) - E.LOG2T).sum()
    v = [ll(s_) for s_ in (1e-3, 1e-5, 1e-7, 1e-9)]
    assert all(b_ > a_ for a_, b_ in zip(v, v[1:]))
    # by 1e-7 every other distance is explained by the uniform part alone, so each factor 100 adds 200 log 100, less
    # the uniform part's share of the 200 on-point terms (about 2e-7 each at sigma = 1e-7)
    assert abs((v[3] - v[2]) - 200 * np.log(100)) < 1e-3
