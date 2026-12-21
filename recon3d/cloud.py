"""Small operations on (n, 3) point arrays, written where the course first needs them."""
import numpy as np


def thin(P, cell=0.2):
    """One point per occupied cube of side `cell`: the mean of the points in it (Section 27.2)."""
    key = np.floor(P / cell).astype(np.int64)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    total = np.zeros((len(count), 3)); np.add.at(total, inverse.ravel(), P)
    return total / count[:, None]
