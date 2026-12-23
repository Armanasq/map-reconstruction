"""Reconstruction metrics between two point sets (Chapter 12).

  distances(a, b) -> for each point of a, the distance to the nearest point of b
  scores(d_acc, d_cmp, thresholds) -> accuracy, completeness, precision, recall and F-score per threshold, Chamfer
                                      and Hausdorff distances
  block_key, paired_boot, detectable -> error bar and smallest detectable difference of a paired comparison (Chapter 13)
  interpolated, nearest, fitted, first_pose, ate -> the absolute trajectory error, each choice apart (Section 41.1)

Accuracy is the mean distance from the reconstruction to the reference, completeness the mean distance from the
reference to the reconstruction. Precision at tau is the share of reconstruction points nearer than tau to the
reference (strictly), recall the share of reference points nearer than tau to the reconstruction. These follow the
dataset's own evaluation code (oxspires_tools/eval.py); Chapter 12 checks that they agree with it.
"""
import numpy as np
from scipy.spatial import cKDTree
from .spires import interp


def distances(a, b):
    return cKDTree(b).query(a, workers=-1)[0]


def scores(d_acc, d_cmp, thresholds=(0.03, 0.05, 0.1, 0.2)):
    out = dict(accuracy=float(d_acc.mean()), completeness=float(d_cmp.mean()), chamfer=float((d_acc.mean() + d_cmp.mean()) / 2),
               hausdorff=float(max(d_acc.max(), d_cmp.max())), at={})
    for t in thresholds:
        p, r = float((d_acc < t).mean()), float((d_cmp < t).mean())
        out["at"][str(t)] = dict(precision=p, recall=r, f_score=0.0 if p + r == 0 else 2 * p * r / (p + r))
    return out


def block_key(p, side=10.0, origin=(0.0, 0.0)):
    """One integer per point (n, 2 or more columns): the square of the given side it lies in."""
    k = np.floor((np.asarray(p)[:, :2] - np.asarray(origin)) / side).astype(np.int64)
    return k[:, 0] * 100_000 + k[:, 1]


def paired_boot(keys, values, n_boot=2000, seed=0):
    """Block bootstrap of several means over the same blocks.

    keys and values: one array per method, with the block of every observation and what was observed there
    (a hit, a squared error). Every draw of blocks is applied to all methods, so the difference of two returned
    arrays is the bootstrap of the paired difference. Returns one array of n_boot means per method."""
    u = np.unique(np.concatenate(keys))
    W = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), n_boot)
    out = []
    for k, v in zip(keys, values):
        i = np.searchsorted(u, k)
        total, count = np.bincount(i, np.asarray(v, float), len(u)), np.bincount(i, None, len(u))
        out.append(W @ total / (W @ count))
    return out


def detectable(se):
    """Smallest true difference that a two-sided 5 % test finds four times in five, for a difference with this
    standard error: 1.96 to leave the interval of no effect, 0.84 more to land beyond it in 80 % of the runs."""
    return (1.96 + 0.84) * se


# The absolute trajectory error, written in Section 41.1. A trajectory is a pair: times (n,) and poses (n, 4, 4).

def interpolated(reference, estimate):
    """Pairs of poses at the estimate's times, with the reference interpolated: times, reference, estimate."""
    t, T = estimate
    G = interp(*reference, t)
    known = np.isfinite(G[:, 0, 0])
    return t[known], G[known], T[known]


def nearest(reference, estimate, tolerance=0.01):
    """Pairs whose own times differ by at most the tolerance; nothing is interpolated."""
    (s, G), (t, T) = reference, estimate
    j = np.clip(np.searchsorted(s, t), 1, len(s) - 1)
    j -= np.abs(s[j - 1] - t) < np.abs(s[j] - t)
    close = np.abs(s[j] - t) <= tolerance
    return t[close], G[j[close]], T[close]


def fitted(G, T, scale=False):
    """Positions of T after the rigid motion (and scale) that brings them closest to those of G (Umeyama 1991)."""
    a, b = G[:, :3, 3], T[:, :3, 3]
    A, B = a - a.mean(0), b - b.mean(0)
    U, S, Vt = np.linalg.svd(A.T @ B / len(a))
    d = np.array([1, 1, np.sign(np.linalg.det(U @ Vt))])
    s = (S * d).sum() / (B**2).sum(1).mean() if scale else 1.0
    return s * B @ (U * d @ Vt).T + a.mean(0)


def first_pose(G, T):
    """Positions of T after the one motion that puts its first pose on the first pose of G."""
    return (G[0] @ np.linalg.inv(T[0]) @ T)[:, :3, 3]


def rms(e):
    return float(np.sqrt(np.mean(e**2)))


def ate(reference, estimate, pair=interpolated, align=fitted, statistic=rms):
    """One number for a trajectory, and the errors and times it was made from."""
    t, G, T = pair(reference, estimate)
    e = np.linalg.norm(align(G, T) - G[:, :3, 3], axis=1)
    return statistic(e), e, t
