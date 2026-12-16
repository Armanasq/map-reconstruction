import numpy as np
import labs.ch24.rangeerr as R
from labs.ch24.diag_plane import planes


def scene(rng, sigma, kappa=-0.002, b=0.02, c=0.01, npatch=40, m=400):
    """Square patches 0.4 m wide on random planes 3-12 m away, each seen from a short track of origins; range error
    kappa rho + b + c (1/cos - 1) plus N(0, sigma) along each beam."""
    P, O, pid = [], [], []
    for s in range(npatch):
        n = rng.normal(size=3); n /= np.linalg.norm(n); e1 = np.cross(n, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
        c0 = n * rng.uniform(3, 12); a = rng.uniform(-0.2, 0.2, (m, 2)); X = c0 + a[:, :1] * e1 + a[:, 1:] * e2
        o = np.outer(rng.uniform(-1, 1, m), [1.0, 0.3, 0.0]) + rng.normal(0, 0.2, (m, 3))
        d = X - o; r = np.linalg.norm(d, axis=1); u = d / r[:, None]; cos = np.abs(u @ n)
        e = kappa * r + b + c * (1 / cos - 1) + rng.normal(0, sigma, m) if sigma else kappa * r + b + c * (1 / cos - 1)
        P.append(X + e[:, None] * u); O.append(o); pid.append(np.full(m, s))
    return np.concatenate(P), np.concatenate(O), np.concatenate(pid)


def test_incidence_term_is_collinear_with_offset_after_patch_offsets():
    rng = np.random.default_rng(1); P, O, pid = scene(rng, 0.0)
    n, c, *_ = planes(P, pid, pid.max() + 1); _, X, *_ = R.design(P, O, pid, n, c)
    Xc = R.center(X, pid, pid.max() + 1)
    assert np.linalg.matrix_rank(Xc / np.linalg.norm(Xc, axis=0)) == 2


def test_plane_range_regressor_recovers_scale_and_offset_without_noise():
    rng = np.random.default_rng(2); P, O, pid = scene(rng, 0.0); k = pid.max() + 1
    n, c, *_ = planes(P, pid, k); y, X, *_ = R.design(P, O, pid, n, c)
    beta, *_ = R.fit(y, X[:, :2], pid, k, 5, rng)
    assert abs(beta[0] + 0.002) < 2e-4 and abs(beta[1] - 0.01) < 1e-3


def test_measured_range_regressor_is_biased_upwards_by_noise():
    rng = np.random.default_rng(3); P, O, pid = scene(rng, 0.015); k = pid.max() + 1
    n, c, *_ = planes(P, pid, k); y, Xp, *_ = R.design(P, O, pid, n, c)
    d = P - O; rho = np.linalg.norm(d, axis=1); nu = ((n[pid]) * d / rho[:, None]).sum(1)
    bm, *_ = R.fit(y, np.stack([nu * rho, nu], 1), pid, k, 5, rng); bp, *_ = R.fit(y, Xp[:, :2], pid, k, 5, rng)
    assert bm[0] - (-0.002) > 3 * abs(bp[0] - (-0.002))
