"""Mistakes that the tests of Chapter 15's programming exercises have to catch (docs/tools/check_exercises.py runs them)."""
MUTANTS = {
    "exact-sums": {
        "cut off instead of rounded": [("np.rint((p - cube * size) / UNIT)", "np.floor((p - cube * size) / UNIT)")],
        "32-bit sums overflow": [("np.zeros((len(key), 4), np.int64)", "np.zeros((len(key), 4), np.int32)"), ("sums[:, 0], sums[:, 1:]", "sums[:, 0].astype(np.int64), sums[:, 1:].astype(np.int64)"),
                                 ("np.add.at(sums, row, np.c_[count, total])", "np.add.at(sums, row, np.c_[count, total].astype(np.int32))")],
        "the cube by truncation": [("np.floor(p / size)", "np.trunc(p / size)")],
        "the counts are not added when merging": [("def exact_merge(*tables):", "def exact_merge(*tables):\n    tables = [(k, np.ones_like(c), t) for k, c, t in tables]")],
        "the corner is left out of the means": [("unpack(key) * size + ", "")],
        "rounded after the sum of doubles": """import numpy as np
from recon3d.voxels import pack, unpack

UNIT = 2.0**-20

def exact_table(p, size):
    cube = np.floor(p / size).astype(np.int64)
    key, row, n = np.unique(pack(cube), return_inverse=True, return_counts=True)
    x = p - cube * size
    total = np.stack([np.bincount(row, x[:, j]) for j in range(3)], 1)
    return key, n, np.rint(total / UNIT).astype(np.int64)

def exact_merge(*tables):
    k, c, t = (np.concatenate(x) for x in zip(*tables))
    key, row = np.unique(k, return_inverse=True)
    s = np.zeros((len(key), 4), np.int64)
    np.add.at(s, row, np.c_[c, t])
    return key, s[:, 0], s[:, 1:]

def exact_means(table, size):
    key, count, total = table
    return unpack(key) * size + total / count[:, None] * UNIT
""",
    },
    "merge-on-disk": {
        "everything held is handed out": [("settled = min(", "settled = max(")],
        "portions are added in pairs, as they come": [("settled = min(held[i][0][-1] for i in going)", "settled = np.inf")],
        "all streams are read to the end first": [("streams = [iter(s) for s in streams]", "streams = [iter([[np.concatenate(x) for x in zip(*s)]]) for s in map(list, streams)]")],
        "the stream that ends first ends the merge": [("        if not going:", "        if len(going) < len(streams):")],
        "an empty portion is taken for the end": [("while held[i] is None or len(held[i][0]) == 0:", "if held[i] is None or len(held[i][0]) == 0:"), ("                if held[i] is None:\n                    break\n", ""),
                                                  ("if h is not None]", "if h is not None and len(h[0])]")],
        "rows of one key are listed, not added": [("yield add_up(*(np.concatenate(x) for x in zip(*ready)))", "yield tuple(np.concatenate(x) for x in zip(*ready))")],
    },
    "second-moments": {
        "plain coordinates": [("x = p - (cube + 0.5) * size", "x = p + 0.0")],
        "relative to the first point, which differs between tables": [("x = p - (cube + 0.5) * size", "x = p - p[0]")],
        "the largest spread": [("eigvalsh(C)[:, 0]", "eigvalsh(C)[:, 2]")],
        "the variance": [("np.sqrt(np.maximum(np.linalg.eigvalsh(C)[:, 0], 0))", "np.maximum(np.linalg.eigvalsh(C)[:, 0], 0)")],
        "the mean is not subtracted": [("second[k] - n * m[:, :, None] * m[:, None, :]", "second[k]")],
        "negative eigenvalues reach the root": [("np.maximum(np.linalg.eigvalsh(C)[:, 0], 0)", "np.linalg.eigvalsh(C)[:, 0] - 1e-18")],
        "the spread along z": [("np.linalg.eigvalsh(C)[:, 0]", "C[:, 2, 2]")],
        "divided by n": [("/ (n - 1)", "/ n")],
    },
}
