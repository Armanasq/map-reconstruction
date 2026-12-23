"""Mistakes that the tests of Chapter 12's programming exercises have to catch (docs/tools/check_exercises.py runs them)."""
MUTANTS = {
    "precision-by-squares": {
        "only the point's own square is loaded": [("rings = int(np.ceil(reach / side))", "rings = 0")],
        "one ring of squares, whatever the threshold": [("rings = int(np.ceil(reach / side))", "rings = 1")],
        "decimals cut off instead of floor": [("np.floor(points[:, :2] / side)", "np.trunc(points[:, :2] / side)")],
        "a distance equal to the threshold counts": [("d[:, None] < taus", "d[:, None] <= taus")],
        "the shares of the squares are averaged": [("hits += (d[:, None] < taus).sum(0)", "hits += (d[:, None] < taus).mean(0)"), ("return hits / len(points)", "return hits / (len(cut) + 1)")],
        "the search stops at the smallest threshold": [("reach = taus.max()", "reach = taus.min()")],
        "the crop has no margin": [("- reach, q", ", q"), ("max(0) + reach", "max(0)")],
        "map points with no survey nearby are left out": [("hits = np.zeros(len(taus))", "hits, n = np.zeros(len(taus)), 0"), ("        if len(around):\n", "        if len(around):\n            n += len(q)\n"), ("/ len(points)", "/ n")],
        "everything is loaded first": """import numpy as np
from scipy.spatial import cKDTree

def precision_by_squares(points, load, side, taus):
    i, j = np.floor(points[:, :2] / side).astype(int).T
    s = np.concatenate([load(a, b) for a in range(i.min() - 3, i.max() + 4) for b in range(j.min() - 3, j.max() + 4)])
    d = cKDTree(s).query(points)[0]
    return np.array([np.mean(d < t) for t in taus])
""",
    },
    "surface-precision": {
        "every point has a vote": [("float(np.mean(np.bincount(row.ravel(), hit) / n))", "float(np.mean(hit))")],
        "a cube with one hit counts as right": [("np.bincount(row.ravel(), hit) / n", "np.bincount(row.ravel(), hit) > 0")],
        "majority vote": [("np.bincount(row.ravel(), hit) / n", "np.bincount(row.ravel(), hit) / n > 0.5")],
        "decimals cut off instead of floor": [("np.floor(points / cell)", "np.trunc(points / cell)")],
        "ground squares instead of cubes": [("np.floor(points / cell)", "np.floor(points[:, :2] / cell)")],
        "one point is kept per cube, the first": [("np.unique(cube, axis=0, return_inverse=True, return_counts=True)", "np.unique(cube, axis=0, return_index=True, return_counts=True)"),
                                                  ("np.bincount(row.ravel(), hit) / n", "hit[row]")],
    },
    "grid-recall": {
        "the area of the disc, at most 1": [("return (np.pi * r**2 - 4 * segment) / spacing**2", "return np.minimum(np.pi * r**2 / spacing**2, 1)")],
        "two segments instead of four": [("4 * segment", "2 * segment")],
        "the triangle is forgotten": [(" - h * np.sqrt(wide**2 - h**2)", "")],
        "nothing is limited above": [("np.clip(np.asarray(tau, float), 0, h * np.sqrt(2))", "np.asarray(tau, float)")],
        "arc cosine without a limit below": [("np.maximum(r, h)", "r")],
        "the formula of a random map (Poisson)": [("return (np.pi * r**2 - 4 * segment) / spacing**2", "return 1 - np.exp(-np.pi * r**2 / spacing**2)")],
    },
}
