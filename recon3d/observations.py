"""How the error of a fused surface depends on what the observations share. Written in Chapter 20. Metres.

A reading of a wall is its true distance, plus a bias b that all readings share, plus the error of its sweep's pose, plus noise of
its own. expected_error() is what the mean of such readings is worth. shared_and_own() goes the other way: from two maps of the
same place, made from different sweeps, to the part of the error they have in common.
"""
import numpy as np
from scipy.spatial import cKDTree

from . import spires as SP
from .pcd import read_pcd, xyz
from .tsdf import fuse, mesh
from .voxels import pack


def expected_error(sweeps, per_sweep, noise, pose=0.0, bias=0.0, memory=0.0):
    """Root mean square error of the mean of per_sweep readings from each of `sweeps` sweeps. memory: the number of sweeps
    after which the correlation of two pose errors has fallen to 1/e; 0 for independent ones."""
    S = np.asarray(sweeps, float); shared = 1.0
    if memory > 0:
        r = np.exp(-1.0 / memory)
        shared = (1 + r) / (1 - r) - 2 * r * (1 - r ** S) / (S * (1 - r) ** 2)
    return np.sqrt(bias ** 2 + pose ** 2 * shared / S + noise ** 2 / (S * per_sweep))


def slope(n, e):
    """Slope of the least-squares line through log e against log n."""
    x, y = np.log(n), np.log(e)
    return np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)


def square_returns(key, ids, lo, size, pad=0.4):
    """Returns of the sweeps `ids` that end in the square lo (2,) to lo + size, pad metres of margin included: sensor
    positions (n, 3), end points (n, 3), sweep numbers (n,). World frame, poses of the reference, repeated returns dropped."""
    ts, T = SP.tum(SP.seq_dir(key) / "processed/trajectory/gt-tum.txt"); sweeps = SP.Sweeps(key); O, P, S = [], [], []
    for i in ids:
        a = sweeps[i]; d = SP.deskew(a[~SP.dual_duplicate_mask(a)], ts, T)
        m = np.all((d["p"][:, :2] >= lo - pad) & (d["p"][:, :2] < lo + size + pad), axis=1)
        O.append(d["o"][m]); P.append(d["p"][m]); S.append(np.full(m.sum(), i))
    return np.concatenate(O), np.concatenate(P), np.concatenate(S)


def survey_square(key, lo, size, margin=0.5):
    """Survey points (n, 3) of the square lo to lo + size and a margin around it. Only for scoring."""
    a = read_pcd(SP.tls_path(key)); ok = np.ones(len(a), bool)
    for axis, c in zip("xy", lo):
        ok &= (a[axis] > c - margin) & (a[axis] < c + size + margin)
    return xyz(a[ok]).astype(np.float64)


def plane_offset(q, survey, tree, front, k=16, reach=0.10):
    """Signed distance (n,) of the points q (n, 3) from the plane through their k nearest survey points within reach,
    positive on the side of `front` (n, 3), the sensor, and the plane's normal (n, 3), which points there. NaN where fewer
    than 6 survey points are in reach."""
    d, i = tree.query(q, k=k, distance_upper_bound=reach, workers=4)
    near = np.isfinite(d); ok = near.sum(1) >= 6; e, normal = np.full(len(q), np.nan), np.full((len(q), 3), np.nan)
    near, i = near[ok], i[ok]
    X = survey[np.where(near, i, i[:, :1])]; w = near[..., None]          # a missing neighbour repeats the first with weight 0
    c = (X * w).sum(1) / w.sum(1); Y = (X - c[:, None]) * w
    n = np.linalg.eigh(np.einsum("nki,nkj->nij", Y, Y))[1][:, :, 0]
    n *= np.sign(np.einsum("ni,ni->n", n, front[ok] - q[ok]))[:, None]
    e[ok] = np.einsum("ni,ni->n", q[ok] - c, n); normal[ok] = n
    return e, normal


def surface(o, p, lo, size, voxel=0.05):
    """Fuse the rays o -> p, mesh the square lo to lo + size, and return its vertices (n, 3), a sensor position that saw each
    one (n, 3), and the triangles (f, 3)."""
    lo_k = np.round(np.asarray(lo) / voxel).astype(np.int64); key, D, W = fuse(o, p, voxel, 3 * voxel)
    v, f = mesh(key, D, W, lo_k, lo_k + int(round(size / voxel)), voxel, 3 * voxel)
    return v, o[cKDTree(p).query(v, workers=4)[1]], f


def cell_means(v, e, cell=0.10, least=3, limit=0.10):
    """Mean of e in each cell of `cell` metres that holds at least `least` vertices v with |e| < limit: packed cell keys, means."""
    ok = np.abs(e) < limit                                                # False for NaN
    key, inv = np.unique(pack(np.floor(v[ok] / cell).astype(np.int64)), return_inverse=True); n = np.bincount(inv)
    return key[n >= least], (np.bincount(inv, e[ok]) / n)[n >= least]


def shared_and_own(a, b):
    """Two maps of one place with errors a = c + x and b = c + y, where x and y are independent of each other and of c: the root mean
    square of c and of x, y. The first is negative when the mean product is negative, which only chance or a wrong model gives."""
    both = np.mean(a * b); return np.sign(both) * np.sqrt(abs(both)), np.sqrt(np.mean((a - b) ** 2) / 2)
