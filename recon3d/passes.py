"""How often a surface element stopped the beams that met it: the likelihood of first echoes with one number per element. Chapter 25. Metres."""
import numpy as np
from numba import config, njit, prange

# OpenMP first: where the machine's TBB is too old, numba would warn at the first parallel loop, and warnings are errors in this course
config.THREADING_LAYER_PRIORITY = ["omp", "tbb", "workqueue"]

MISS_WEIGHT, HIT_WEIGHT = 0.4, 0.85          # log-odds of a pass and of a hit, the published defaults of OctoMap


def elements(v, f, size=0.05):
    """The surface of a mesh as one plane per voxel: voxel (n, 3), centre (n, 3), unit normal (n, 3), and the element of each triangle (f,)."""
    a, b, c = (v[f[:, j]].astype(float) for j in range(3))
    N = 0.5 * np.cross(b - a, c - a); area = np.linalg.norm(N, axis=1); mid = (a + b + c) / 3
    k, of = np.unique(np.floor(mid / size).astype(np.int64), axis=0, return_inverse=True); of = of.ravel()
    total = lambda w: np.stack([np.bincount(of, w[:, j], len(k)) for j in range(3)], 1)
    w = np.maximum(area, 1e-15); centre = total(mid * w[:, None]) / np.bincount(of, w, len(k))[:, None]
    n = total(N); length = np.linalg.norm(n, axis=1); flat = length > 1e-12
    n[flat] /= length[flat, None]; n[~flat] = 0.0        # an element whose triangles cancel out has no side to cross
    return k, centre, n, of


@njit(parallel=True, cache=True)
def _count(o, p, grid, lo, centre, normal, size, along, behind, parts):
    n = len(p); m = len(centre); H = np.zeros((parts, m), np.int64); M = np.zeros((parts, m), np.int64)
    top = np.array(grid.shape)
    for q in prange(parts):
        k = np.zeros(3, np.int64); step = np.zeros(3, np.int64); tn = np.zeros(3); dt = np.zeros(3); u = np.zeros(3)
        for i in range(q * n // parts, (q + 1) * n // parts):
            r = 0.0
            for a in range(3):
                u[a] = p[i, a] - o[i, a]; r += u[a] ** 2
            r = np.sqrt(r)
            if not r > 0:
                continue
            t0, t1 = 0.0, r + along
            for a in range(3):
                u[a] /= r; lo_a = lo[a] * size; hi_a = (lo[a] + top[a]) * size
                if abs(u[a]) < 1e-12:
                    if o[i, a] < lo_a or o[i, a] >= hi_a:
                        t1 = -1.0
                else:
                    x, y = (lo_a - o[i, a]) / u[a], (hi_a - o[i, a]) / u[a]
                    t0, t1 = max(t0, min(x, y)), min(t1, max(x, y))
            if t0 >= t1:
                continue
            for a in range(3):
                x = o[i, a] + (t0 + 1e-9) * u[a]; k[a] = min(max(int(np.floor(x / size)) - lo[a], 0), top[a] - 1)
                step[a] = 1 if u[a] > 0 else -1; dt[a] = size / abs(u[a]) if abs(u[a]) > 1e-12 else np.inf
                edge = (k[a] + lo[a] + (1 if u[a] > 0 else 0)) * size
                tn[a] = (edge - o[i, a]) / u[a] if abs(u[a]) > 1e-12 else np.inf
            near, best = along, -1
            while True:
                e = grid[k[0], k[1], k[2]]
                if e >= 0:
                    d = s = 0.0
                    for a in range(3):
                        d += u[a] * normal[e, a]; s += (centre[e, a] - o[i, a]) * normal[e, a]
                    if abs(d) > 1e-9:
                        t = s / d; inside = t > 0
                        for a in range(3):
                            x = (o[i, a] + t * u[a]) / size - lo[a] - k[a]; inside = inside and x >= -1e-9 and x < 1 + 1e-9
                        if inside:
                            if abs(t - r) <= near:
                                near, best = abs(t - r), e
                            elif t < r - along and (r - t) * abs(d) > behind:
                                M[q, e] += 1
                a = 0 if tn[0] <= tn[1] and tn[0] <= tn[2] else (1 if tn[1] <= tn[2] else 2)
                if tn[a] >= t1:
                    break
                k[a] += step[a]; tn[a] += dt[a]
                if k[a] < 0 or k[a] >= top[a]:
                    break
            if best >= 0:
                H[q, best] += 1
    hits = np.zeros(m, np.int64); passes = np.zeros(m, np.int64)
    for q in range(parts):
        hits += H[q]; passes += M[q]
    return hits, passes


def count(o, p, k, centre, normal, size=0.05, along=0.15, behind=0.05, parts=16):
    """Beams o -> p (n, 3) that ended at each element and that went through it: hits (m,), passes (m,).

    A beam meets an element where it crosses its plane inside its voxel. It ended at the crossing nearest to its return, at most `along`
    away. It went through every crossing that lies more than `along` before the return and whose plane the return lies more than `behind`
    behind; a grazing beam that ends on the same surface does neither."""
    lo = k.min(0) - 1; grid = np.full(k.max(0) - lo + 2, -1, np.int32); grid[tuple((k - lo).T)] = np.arange(len(k))
    return _count(np.asarray(o, float), np.asarray(p, float), grid, lo, centre, normal, size, along, behind, parts)


def stops(hits, passes):
    """The most likely probability that an element stops a beam: hits / (hits + passes), NaN where no beam met it."""
    n = hits + passes
    return np.where(n > 0, hits / np.maximum(n, 1), np.nan)


def loglik(p, hits, passes):
    """Log-likelihood of the first echoes, sum of h ln p + m ln(1 - p) over the elements."""
    from scipy.special import xlog1py, xlogy
    return float((xlogy(hits, p) + xlog1py(passes, -p)).sum())


def interval(hits, passes, level=0.95):
    """Interval of the probability from the posterior Beta(h + 1/2, m + 1/2)."""
    from scipy.stats import beta
    a = (1 - level) / 2
    return beta.ppf(a, hits + 0.5, passes + 0.5), beta.ppf(1 - a, hits + 0.5, passes + 0.5)


def stays(hits, passes, hit=HIT_WEIGHT, miss=MISS_WEIGHT):
    """True where the hits outweigh the passes; an element no beam met stays, since nothing speaks against it."""
    return hit * hits >= miss * passes
