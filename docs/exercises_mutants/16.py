MUTANTS = {
    "pull-at-points": {
        "points in one cell pull once": [
            ("diagonal += alpha * np.bincount(at, minlength=n)", "diagonal[at] += alpha")],
        "end cells have two neighbours": [("    diagonal[[0, -1]] = 1.0  # an end cell has one neighbour\n", "")],
        "flow with the wrong sign": [("np.r_[0.0, v] - np.r_[v, 0.0]", "np.r_[v, 0.0] - np.r_[0.0, v]")],
        "weight squared": [("alpha * np.bincount", "alpha**2 * np.bincount")],
        "full matrix": """import numpy as np
def solve_line(v, at, alpha):
    n = len(v) + 1
    G = np.zeros((n - 1, n))
    G[np.arange(n - 1), np.arange(n - 1)] = -1
    G[np.arange(n - 1), np.arange(1, n)] = 1
    A = G.T @ G + alpha * np.diag(np.bincount(at, minlength=n))
    return np.linalg.solve(A, G.T @ np.asarray(v))
""",
    },
    "trim-doorways": {
        "corners only": """import numpy as np
from scipy.spatial import cKDTree
def supported(V, F, P, reach, tol=0.005):
    return ~(cKDTree(P).query(V)[0] > reach)[F].any(1)
""",
        "corners and centre": """import numpy as np
from scipy.spatial import cKDTree
def supported(V, F, P, reach, tol=0.005):
    tree = cKDTree(P)
    near = tree.query(V)[0] <= reach
    return near[F].all(1) & (tree.query(V[F].mean(1))[0] <= reach)
""",
        "long edges instead of distances": """import numpy as np
from scipy.spatial import cKDTree
def supported(V, F, P, reach, tol=0.005):
    T = V[F]
    edge = np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2).max(1)
    return (edge < 4 * reach) & (cKDTree(P).query(T)[0] <= reach).all(1)
""",
        "drops everything that is not decided at once": [("keep[owner[d > reach]] = False", "keep[owner[d + r > reach]] = False")],
        "the middle piece is forgotten": [("(CA, BC, C), (AB, BC, CA))", "(CA, BC, C))"), ("np.tile(owner[undecided], 4)", "np.tile(owner[undecided], 3)")],
        "stops cutting too early": [("(r > tol)", "(r > 0.2)")],
    },
    "cheapest-row": {
        "majority in every cell": """import itertools
import numpy as np
def cheapest_row(empty, full, c=1):
    label = np.asarray(full) > np.asarray(empty)
    return label, empty[label].sum() + full[~label].sum() + c * np.sum(label[1:] != label[:-1])
""",
        "labels decided on the way forward": """import itertools
import numpy as np
def cheapest_row(empty, full, c=1):
    a, b, label = 0, 0, []
    for e, f in zip(np.asarray(empty).tolist(), np.asarray(full).tolist()):
        a, b = min(a, b + c) + f, min(b, a + c) + e
        label.append(b < a)
    return np.array(label), min(a, b)
""",
        "votes the wrong way round": [("np.asarray(full).tolist(), np.asarray(empty).tolist()", "np.asarray(empty).tolist(), np.asarray(full).tolist()")],
        "a face costs only on entering the solid": [("b + c < a, a + c < b", "b < a, a + c < b"), ("min(a, b + c)", "min(a, b)")],
        "one state is updated before the other is read": [
            ("a, b = min(a, b + c) + if_empty[i], min(b, a + c) + if_full[i]",
             "a = min(a, b + c) + if_empty[i]; b = min(b, a + c) + if_full[i]")],
        "starts reading back from the empty state": [("state = b < a", "state = False")],
    },
}
