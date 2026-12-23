"""Mistakes that the tests of Chapter 14's programming exercises have to catch (docs/tools/check_exercises.py runs them)."""
MUTANTS = {
    "pose-per-column": {
        "column times from a nominal revolution of 0.1 s": [("mean = np.bincount(column, t - start, 600) / np.maximum(count, 1)", "mean = np.arange(600) * 0.1 / 600")],
        "times kept in float32": [("start + mean", "(start + mean).astype(np.float32)")],
        "empty columns divide by zero": [("np.maximum(count, 1)", "count")],
        "the nearest stored pose, no interpolation": [("share = ((when - ts[j - 1]) / (ts[j] - ts[j - 1]))[:, None]", "share = np.ones((600, 1))"), ("(when).as_matrix()", "(ts[j]).as_matrix()")],
        "one pose for the sweep": [("start + mean", "start + np.full(600, np.mean(t - start))")],
        "columns numbered by rank, the empty ones skipped": [("    start = t.min()\n", "    start = t.min()\n    rank = np.unique(column, return_inverse=True)[1]\n"), ("R[column], p) + at[column]", "R[rank], p) + at[rank]")],
        "transposed rotation": [('"nij,nj->ni"', '"nji,nj->ni"')],
        "the position is left out": [(" + at[column]", "")],
        "the first return of each column only, taken in file order": [("mean = np.bincount(column, t - start, 600) / np.maximum(count, 1)", "mean = np.zeros(600); mean[np.sort(column)] = np.sort(t - start)[::-1]")],
        "the slow program": """import numpy as np
from scipy.spatial.transform import Rotation, Slerp

def place_by_column(p, t, column, ts, T):
    out = np.empty_like(p)
    for n in range(len(p)):
        j = np.searchsorted(ts, t[n])
        share = (t[n] - ts[j - 1]) / (ts[j] - ts[j - 1])
        turns = Rotation.from_matrix(T[j - 1:j + 1, :3, :3])
        R = Slerp([0, 1], turns)(share).as_matrix()
        out[n] = R @ p[n] + (1 - share) * T[j - 1, :3, 3] + share * T[j, :3, 3]
    return out
""",
    },
    "clock-offset": {
        "the sign": [("offset += x[3]", "offset -= x[3]")],
        "stamps late instead of early": [("return offset, ", "return -offset, ")],
        "one fit, no second try": [("range(6)", "range(1)")],
        "no allowance for a tilted plane": [("A = np.c_[np.ones(len(W)), along, -speed @ axes[:, 0]]", "A = np.c_[np.ones(len(W)), 0 * along + np.random.default_rng(0).normal(size=along.shape), -speed @ axes[:, 0]]")],
        "the velocity of the rig, without its turning": [("speed = (world(t + offset + h) - world(t + offset - h)) / (2 * h)", "speed = (pose_at(t + offset + h)[1] - pose_at(t + offset - h)[1]) / (2 * h)")],
        "speed along the wall instead of across it": [("-speed @ axes[:, 0]]", "-speed @ axes[:, 1]]")],
        "the standard error of a mean": [("variance * np.linalg.inv(A.T @ A)[3, 3]", "variance / len(d)")],
        "the noise level is forgotten": [("variance * np.linalg.inv", "1e-6 * np.linalg.inv")],
    },
}
