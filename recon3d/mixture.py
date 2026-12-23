"""Readings of a surface that do not all come from it: mixtures fitted by EM. Written in Chapter 21. Metres.

The readings come as two arrays of one length: d (n,), and cell (n,), the number of the voxel each belongs to, 0 to cells - 1, every
number used at least once. Each voxel has a surface of its own at mu (cells,). With probability share a reading is from the surface
and then normal about mu with standard deviation sigma; otherwise it is anywhere from -BAND to BAND with equal chance.
"""
import numpy as np
from scipy.special import digamma, gammaln, polygamma

BAND = 0.15                                      # half the width of the band around a surface in which readings count (Chapter 18)


# the mixture, by EM (Sections 21.2 and 21.3)

def e_step(d, mu, sigma, share, band=BAND):
    """For readings d (n,), the probability r (n,) that each is from the surface, and log p(d) (n,). mu: one number, or one per reading."""
    surface = np.log(share) - 0.5 * np.log(2 * np.pi * sigma ** 2) - 0.5 * ((d - mu) / sigma) ** 2
    other = np.log1p(-share) - np.log(2 * band)
    logp = np.logaddexp(surface, other)          # log(exp(surface) + exp(other)), without underflow
    return np.exp(surface - logp), logp


def m_step(cell, d, r, mu):
    """New mu (cells,), sigma and share from the probabilities r. A voxel without any surface reading keeps its mu."""
    cells = len(mu); weight = np.bincount(cell, r, cells); mu = mu.copy()
    some = weight > 0
    mu[some] = np.bincount(cell, r * d, cells)[some] / weight[some]
    sigma = np.sqrt(np.sum(r * (d - mu[cell]) ** 2) / r.sum())
    return mu, max(sigma, 1e-6), min(r.mean(), 1 - 1e-12)


def fit_mixture(cell, d, mu, sigma=0.02, share=0.9, free_sigma=False, rounds=300, tol=1e-10):
    """EM from the start mu (cells,), sigma, share. Returns mu, sigma, share and the log-likelihood before every round.
    With free_sigma and voxels of few readings the likelihood has no maximum, and sigma goes to its floor (Section 21.3)."""
    trace = []
    for _ in range(rounds):
        r, logp = e_step(d, mu[cell], sigma, share); trace.append(logp.sum())
        mu, s, share = m_step(cell, d, r, mu)
        sigma = s if free_sigma else sigma
        if len(trace) > 1 and trace[-1] - trace[-2] < tol * abs(trace[-1]):
            break
    return mu, sigma, share, np.array(trace)


def never_falls(trace, rel=1e-9):
    """Whether no value lies below the one before it by more than rounding."""
    trace = np.asarray(trace); return bool(np.all(np.diff(trace) >= -rel * np.abs(trace[1:])))


def missing_share(d, mu, sigma, share):
    """How much of what the readings of one voxel say about mu is lost because their causes are hidden: near the solution, one round
    of EM leaves this part of the remaining error (Section 21.3)."""
    r, _ = e_step(d, mu, sigma, share); return np.sum(r * (1 - r) * ((d - mu) / sigma) ** 2) / r.sum()


# Student's t, by ECME (Section 21.4)

def t_loglik(d, mu, sigma, nu):
    q = ((d - mu) / sigma) ** 2
    return len(d) * (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi * sigma ** 2)) - (nu + 1) / 2 * np.log1p(q / nu).sum()


def t_slopes(d, mu, sigma, nu):
    """First and second derivative of t_loglik with respect to nu."""
    n, q = len(d), ((d - mu) / sigma) ** 2
    g = n / 2 * (digamma((nu + 1) / 2) - digamma(nu / 2) - 1 / nu)
    g += np.sum((nu + 1) / 2 * q / (nu * (nu + q)) - 0.5 * np.log1p(q / nu))
    h = n / 4 * (polygamma(1, (nu + 1) / 2) - polygamma(1, nu / 2) + 2 / nu ** 2)
    h += np.sum(q / (nu * (nu + q)) - (nu + 1) / 2 * q * (2 * nu + q) / (nu * (nu + q)) ** 2)
    return g, h


def nu_step(d, mu, sigma, nu, check=True):
    """One Newton step for nu, taken in log nu. With check it is halved until the log-likelihood does not fall."""
    before = t_loglik(d, mu, sigma, nu); g, h = t_slopes(d, mu, sigma, nu)
    g, h = g * nu, h * nu ** 2 + g * nu                               # the slopes in log nu
    step = -g / h if h < 0 else np.sign(g)
    for _ in range(31):
        new = float(np.clip(nu * np.exp(step), 0.05, 1e4)); after = t_loglik(d, mu, sigma, new)
        if after >= before or not check:
            return new, after
        step /= 2
    return nu, before


def fit_t(cell, d, mu, sigma=0.02, nu=30.0, free_sigma=False, check=True, rounds=300, tol=1e-10):
    """Student's t with one mu per voxel, by ECME. Returns mu, sigma, nu and the log-likelihood after every half round."""
    cells = len(mu); trace = [t_loglik(d, mu[cell], sigma, nu)]
    for _ in range(rounds):
        w = (nu + 1) / (nu + ((d - mu[cell]) / sigma) ** 2)
        mu = np.bincount(cell, w * d, cells) / np.bincount(cell, w, cells)
        if free_sigma:
            sigma = max(np.sqrt(np.mean(w * (d - mu[cell]) ** 2)), 1e-6)
        trace.append(t_loglik(d, mu[cell], sigma, nu))
        nu, after = nu_step(d, mu[cell], sigma, nu, check); trace.append(after)
        if trace[-1] - trace[-3] < tol * abs(trace[-1]):
            break
    return mu, sigma, nu, np.array(trace)


# the mixture with priors, by variational EM (Section 21.5)

def kl_normal(m, s, prior_sd):
    return 0.5 * ((m ** 2 + s ** 2) / prior_sd ** 2 - 1) - np.log(s / prior_sd)


def kl_gamma(a, b, a0, b0):
    return (a - a0) * digamma(a) - gammaln(a) + gammaln(a0) + a0 * np.log(b / b0) + a * (b0 - b) / b


def kl_beta(a, b):
    """From Beta(a, b) to the flat Beta(1, 1)."""
    return gammaln(a + b) - gammaln(a) - gammaln(b) + (a - 1) * (digamma(a) - digamma(a + b)) + (b - 1) * (digamma(b) - digamma(a + b))


def fit_variational(cell, d, mu, sigma=0.02, share=0.9, rounds=300, tol=1e-10, prior_sd=1.0, a0=1e-3, b0=1e-3, band=BAND):
    """Mean-field variational EM. Every voxel gets a normal belief about its surface, mean m and standard deviation s (cells,); sigma
    and share are the values their beliefs centre on. Returns m, s, sigma, share and the bound before every round."""
    cells, n = len(mu), len(d); m, s = mu.copy(), np.full(cells, 0.01)
    a, b = 1.0, sigma ** 2; yes, no = 1 + share * n, 1 + (1 - share) * n; bound = []
    for _ in range(rounds):
        # beliefs about the causes: e_step with expectations in place of values
        total = digamma(yes + no); precision = a / b
        surface = digamma(yes) - total + 0.5 * (digamma(a) - np.log(b)) - 0.5 * np.log(2 * np.pi) - 0.5 * precision * ((d - m[cell]) ** 2 + s[cell] ** 2)
        other = digamma(no) - total - np.log(2 * band)
        logp = np.logaddexp(surface, other); r = np.exp(surface - logp)
        bound.append(logp.sum() - kl_normal(m, s, prior_sd).sum() - kl_gamma(a, b, a0, b0) - kl_beta(yes, no))
        # beliefs about the surfaces, the noise, the share
        weight = np.bincount(cell, r, cells)
        s = 1 / np.sqrt(1 / prior_sd ** 2 + precision * weight)
        m = s ** 2 * precision * np.bincount(cell, r * d, cells)
        a = a0 + 0.5 * weight.sum(); b = b0 + 0.5 * np.sum(r * ((d - m[cell]) ** 2 + s[cell] ** 2))
        yes, no = 1 + weight.sum(), 1 + n - weight.sum()
        if len(bound) > 1 and bound[-1] - bound[-2] < tol * abs(bound[-1]):
            break
    return m, s, np.sqrt(b / a), yes / (yes + no), np.array(bound)


# one pass over a stream (Section 21.6)

class Stream:
    """The mixture fitted while the readings arrive, sigma fixed. Holds two sums per voxel and forgets the readings."""

    def __init__(self, cells, sigma=0.02, share=0.9):
        self.weight, self.moment, self.mu = np.zeros(cells), np.zeros(cells), np.full(cells, np.nan)
        self.sigma, self.share, self.seen = sigma, share, 0

    def add(self, cell, d, learn_share=True):
        """Take in the readings d of one sweep. A voxel seen for the first time starts at the mean of this sweep's readings of it."""
        cells = len(self.mu); count = np.bincount(cell, minlength=cells)
        new = np.isnan(self.mu) & (count > 0)
        self.mu[new] = np.bincount(cell, d, cells)[new] / count[new]
        r = np.ones(len(d)) if self.share == 1 else e_step(d, self.mu[cell], self.sigma, self.share)[0]
        self.weight += np.bincount(cell, r, cells); self.moment += np.bincount(cell, r * d, cells); self.seen += len(d)
        some = self.weight > 0
        self.mu[some] = self.moment[some] / self.weight[some]
        if learn_share and self.share < 1:
            self.share = min(self.weight.sum() / self.seen, 1 - 1e-12)
