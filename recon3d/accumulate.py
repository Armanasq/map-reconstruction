"""A point-cloud map as sums per voxel, which can be added up in any order and in pieces. Written in Chapter 15."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .voxels import pack


@dataclass
class Table:
    """One row per occupied voxel, sorted by key: how many points fell into it and the sum of their coordinates."""
    size: float
    key: np.ndarray                 # (m,) int64, voxels.pack of the voxel's indices
    count: np.ndarray               # (m,) int64
    total: np.ndarray               # (m, 3) metres

    def means(self):
        return self.total / self.count[:, None]


def voxel_keys(p, size):
    return pack(np.floor(p / size).astype(np.int64))


def _add_up(size, key, count, total):
    key, row = np.unique(key, return_inverse=True)
    count = np.bincount(row, count, len(key)).astype(np.int64)
    total = np.stack([np.bincount(row, total[:, j], len(key)) for j in range(3)], 1)
    return Table(size, key, count, total)


def table(p, size):
    """The points p (n, 3) sorted into cubes of side `size` (m)."""
    return _add_up(size, voxel_keys(p, size), np.ones(len(p)), p)


def merge(*tables):
    """The table of all the points that went into the given ones."""
    if len({t.size for t in tables}) != 1:
        raise ValueError("tables of different voxel sizes cannot be added")
    return _add_up(tables[0].size, *(np.concatenate([getattr(t, f) for t in tables]) for f in ("key", "count", "total")))


def accumulate(clouds, size, batch=2_000_000):
    """The table of an endless supply of clouds. At most `batch` points and one cloud more wait to be sorted in."""
    done, waiting, held = [], [], 0
    for p in clouds:
        waiting.append(p); held += len(p)
        if held >= batch:
            done.append(table(np.concatenate(waiting), size)); waiting, held = [], 0
            while len(done) > 1 and len(done[-1].key) > len(done[-2].key) / 2:            # merge like with like: each row moves few times
                done.append(merge(done.pop(), done.pop()))
    if waiting:
        done.append(table(np.concatenate(waiting), size))
    return merge(*done)


def lookup(key, value, wanted, missing=0):
    """value[i] where key[i] == wanted, for a sorted key; `missing` where there is none."""
    i = np.minimum(np.searchsorted(key, wanted), len(key) - 1)
    return np.where(key[i] == wanted, value[i], missing)


def neighbour_distance(X, k=20, chunk=500_000):
    """For each point the mean distance to its k nearest points, itself counted as the first."""
    tree = cKDTree(X)
    return np.concatenate([tree.query(X[i:i + chunk], k=k, workers=4)[0].mean(1) for i in range(0, len(X), chunk)])


def keep_dense(X, k=20, ratio=2.0):
    """Statistical outlier removal as Open3D does it: False where the mean neighbour distance is `ratio` standard deviations above average."""
    d = neighbour_distance(X, k)
    ok = d > 0
    return ok & (d < d[ok].mean() + ratio * d[ok].std(ddof=1))
