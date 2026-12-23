"""recon3d/mixture.py against hand numbers, SciPy, direct maximisation, an exact belief on a grid, and the Chapter 21 lab."""
import numpy as np
import pytest
from scipy import integrate, optimize, stats

import recon3d.mixture as X
from labs.ch21 import em as LAB


def made_up(n, seed=21, share=0.8, mu=0.013, sigma=0.010):
    g = np.random.default_rng(seed)
    return np.where(g.random(n) < share, g.normal(mu, sigma, n), g.uniform(-X.BAND, X.BAND, n))


def voxels(cells, per, g, share=0.8, sigma=0.01):
    truth = g.uniform(-.05, .05, cells); cell = np.repeat(np.arange(cells), per); n = len(cell)
    return truth, cell, np.where(g.random(n) < share, truth[cell] + g.normal(0, sigma, n), g.uniform(-X.BAND, X.BAND, n))


def test_one_round_by_hand():
    d = np.array([0, .02, .15]); r, logp = X.e_step(d, 0., .01, .5)
    assert np.allclose(r, [.9229, .6183, 0], atol=1e-4) and np.isclose(logp[1], np.log(.5 * 5.3991 + .5 / .3), atol=1e-5)
    mu, sigma, share = X.m_step(np.zeros(3, int), d, r, np.zeros(1))
    assert np.allclose([1000 * mu[0], 1000 * sigma, share], [8.02, 9.80, .5137], atol=5e-3)


def test_density_adds_up_to_one():
    f = lambda x: np.exp(X.e_step(np.array([x]), .01, .01, .7)[1][0])
    assert np.isclose(integrate.quad(f, -.15, .15, points=[.01], epsabs=1e-10)[0], 1, atol=1e-8)


def test_em_finds_the_maximum_that_a_minimiser_finds():
    d = made_up(20_000); one = np.zeros(len(d), int)
    mu, sigma, share, trace = X.fit_mixture(one, d, np.array([d.mean()]), free_sigma=True)
    assert abs(mu[0] - .013) < 5e-4 and abs(sigma - .01) < 5e-4 and abs(share - .8) < .015 and X.never_falls(trace)
    f = lambda q: -X.e_step(d, q[0] / 100, np.exp(q[1]), 1 / (1 + np.exp(-q[2])))[1].sum()
    o = optimize.minimize(f, [1, np.log(.02), 1], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-7, maxiter=4000))
    assert np.isclose(-o.fun, trace[-1], atol=1e-3) and abs(o.x[0] / 100 - mu[0]) < 1e-6
    lab = LAB.em_mix(one, d, 1, np.array([d.mean()]))
    assert np.allclose([mu[0], sigma, share], [lab["mu"][0], lab["sigma"], lab["pi"]], rtol=1e-9)


def test_rate_is_the_missing_share():
    d = np.r_[made_up(40, 3), .08, .09]; mu = d.mean(); steps = []
    for _ in range(40):
        r, _ = X.e_step(d, mu, .02, .85); new = np.sum(r * d) / r.sum(); steps.append(new - mu); mu = new
    late = [b / a for a, b in zip(steps, steps[1:]) if abs(b) > 1e-11][-1]
    assert np.isclose(late, X.missing_share(d, mu, .02, .85), rtol=1e-3)


def test_free_sigma_runs_away_with_single_readings():
    # the readings of the full voxel are 1 cm apart: two that nearly coincide would hold sigma at their distance
    cell = np.r_[np.arange(30), np.full(9, 30)]; d = np.r_[np.linspace(-.1, .1, 30), np.linspace(-.04, .04, 9)]
    start = np.bincount(cell, d) / np.bincount(cell)
    *_, sigma, share, trace = X.fit_mixture(cell, d, start, sigma=1e-3, free_sigma=True, rounds=100, tol=-1)
    assert sigma == 1e-6 and X.never_falls(trace[:-1])                           # the floor of m_step
    tops = [X.e_step(d, start[cell], s, .5)[1].sum() for s in (1e-3, 1e-30, 1e-150)]
    assert tops[0] < tops[1] < tops[2] and tops[2] > 10_000                      # 30 readings, 345 = log(1e150) each


def test_t_against_scipy_and_checked_newton():
    d = .013 + .01 * np.random.default_rng(21).standard_t(4, 100_000); one = np.zeros(len(d), int); start = np.array([d.mean()])
    assert np.isclose(X.t_loglik(d, .01, .012, 3.), stats.t.logpdf(d, 3, .01, .012).sum())
    mu, sigma, nu, trace = X.fit_t(one, d, start, nu=200., free_sigma=True)
    assert X.never_falls(trace) and abs(nu - 4) < .1
    assert np.allclose([nu, mu[0], sigma], stats.t.fit(d), rtol=2e-3)
    assert not X.never_falls(X.fit_t(one, d, start, nu=200., free_sigma=True, check=False)[3])
    for v in (2., 30.):
        h = 1e-4 * v; f = lambda x: X.t_loglik(d, .013, .01, x); s = lambda x: X.t_slopes(d, .013, .01, x)
        assert np.isclose(s(v)[0], (f(v + h) - f(v - h)) / 2 / h, rtol=1e-5)
        assert np.isclose(s(v)[1], (s(v + h)[0] - s(v - h)[0]) / 2 / h, rtol=1e-5)


def test_kl_terms_by_integration():
    def kl(q, p, lo, hi):
        return integrate.quad(lambda x: q.pdf(x) * (q.logpdf(x) - p.logpdf(x)), lo, hi, limit=200)[0]
    assert np.isclose(X.kl_normal(.1, .03, .5), kl(stats.norm(.1, .03), stats.norm(0, .5), -.3, .5))
    assert np.isclose(X.kl_gamma(5, 2, 1.5, .3), kl(stats.gamma(5, scale=.5), stats.gamma(1.5, scale=1 / .3), 0, 60))
    assert np.isclose(X.kl_beta(8, 3), kl(stats.beta(8, 3), stats.beta(1, 1), 0, 1))


def test_variational_bound_lab_and_intervals():
    truth, cell, d = voxels(1500, 20, np.random.default_rng(5)); start = np.median(d.reshape(1500, 20), 1)
    m, s, sigma, share, bound = X.fit_variational(cell, d, start)
    lab = LAB.vb_mix(cell, d, 1500, start)
    assert X.never_falls(bound) and np.allclose(m, lab["mu"], atol=1e-9) and np.isclose(sigma, lab["sigma"], rtol=1e-6)
    inside = np.mean(np.abs(m - truth) < 1.96 * s); assert .91 < inside < .95    # too narrow, as Section 21.5 finds
    r, _ = X.e_step(d, m[cell], sigma, share); w = np.bincount(cell, r)
    missing = np.minimum(np.bincount(cell, r * (1 - r) * ((d - m[cell]) / sigma) ** 2) / w, .95)
    assert np.mean(np.abs(m - truth) < 1.96 * s / np.sqrt(1 - missing)) > inside + .005


def test_stream_with_share_one_is_the_running_mean():
    _, cell, d = voxels(200, 15, np.random.default_rng(8)); sweep = np.random.default_rng(9).integers(0, 10, len(d))
    s = X.Stream(200, share=1)
    for k in range(10):
        s.add(cell[sweep == k], d[sweep == k])
    assert np.allclose(s.mu, np.bincount(cell, d) / 15, atol=1e-15) and s.share == 1
    s = X.Stream(200); lab = LAB.online_mix(cell, d, sweep, 200, sigma=.02, free_sigma=False)
    for k in range(10):
        s.add(cell[sweep == k], d[sweep == k])
    assert np.allclose(s.mu, lab["mu"], atol=1e-12) and np.isclose(s.share, lab["pi"])


if __name__ == "__main__":
    pytest.main([__file__])
