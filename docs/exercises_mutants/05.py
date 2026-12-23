"""Mistakes that the tests of Chapter 5's programming exercises have to catch (docs/tools/check_exercises.py)."""
MUTANTS = {
    "orient-normals": {
        "all normals up": [("    N, n = len(p), n.copy()\n", "    return n * np.where(n[:, 2:] < 0, -1, 1)\n")],
        "away from the centre of the points": [("    N, n = len(p), n.copy()\n",
            "    return n * np.where(((p - p.mean(0)) * n).sum(1) < 0, -1, 1)[:, None]\n")],
        "neighbours in any order, no weights": [("1.001 - alike", "1.0 + 0 * alike")],
        "tree by distance": [("1.001 - alike", "np.linalg.norm(p[i] - p[j], axis=1)")],
        "weight 0 for parallel normals, the edge is lost": [("1.001 - alike", "np.maximum(1 - alike, 0)")],
        "sign ignored in the weight": [("np.abs((n[i] * n[j]).sum(1))", "(n[i] * n[j]).sum(1)")],
        "only the first piece": [("range(pieces)", "range(1)")],
        "root not turned up": [("        n[root] *= 1 if n[root, 2] >= 0 else -1\n", "")],
        "compares with the old normals": [("n[a] @ n[before[a]] < 0", "old[a] @ old[before[a]] < 0"), ("n.copy()", "n.copy(); old = n.copy()")],
    },
    "voxel-fault": {
        "floor, but still the bare hash": [("    _, slot = np.unique(k, axis=0, return_inverse=True)\n",
            "    slot = (k[:, 0] * 73856093 ^ k[:, 1] * 19349663 ^ k[:, 2] * 83492791) % 1_000_003\n"
            "    slot = np.unique(slot, return_inverse=True)[1]\n")],
        "index compared, but still cut towards zero": [("np.floor(p / v).astype(np.int64)", "(p / v).astype(np.int64)")],
        "rounded to the nearest index": [("np.floor(p / v)", "np.round(p / v)")],
        "first point instead of the mean": [("    return np.stack([np.bincount(slot, p[:, i]) / count for i in range(3)], 1)",
            "    return p[np.unique(slot, return_index=True)[1]]")],
        "centre of the voxel": [("    return np.stack([np.bincount(slot, p[:, i]) / count for i in range(3)], 1)",
            "    return (np.unique(k, axis=0) + 0.5) * v")],
    },
}
