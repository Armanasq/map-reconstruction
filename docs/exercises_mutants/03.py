"""Mistakes that the tests of Chapter 3's programming exercises have to catch (docs/tools/check_exercises.py)."""
MUTANTS = {
    "solve-free": {
        "normal equations, nothing reported": """import numpy as np
def solve_free(A, b, tol=1e-9):
    return np.linalg.solve(A.T @ A, A.T @ b), np.zeros((A.shape[1], 0))
""",
        "pseudo-inverse, nothing reported": """import numpy as np
def solve_free(A, b, tol=1e-9):
    return np.linalg.pinv(A) @ b, np.zeros((A.shape[1], 0))
""",
        "columns not scaled": [("size = np.where(size > 0, size, 1.0)", "size = np.ones(A.shape[1])")],
        "a column of zeros divides by zero": [("    size = np.where(size > 0, size, 1.0)\n", "")],
        "only an exact zero counts as free": [("s > tol * s[0]", "s > 0")],
        "free directions left in scaled unknowns": [("Vt[~keep].T / size[:, None]", "Vt[~keep].T")],
        "solution left in scaled unknowns": [("/ s[keep]) / size", "/ s[keep])")],
        "smallest solution of the scaled problem": [("x - F @ (F.T @ x)", "x")],
    },
    "height-sd": {
        "not centred, normal equations in map coordinates": """import numpy as np
def height_sd(xy, sigma, q):
    G, g = np.c_[np.ones(len(xy)), xy], np.c_[np.ones(len(q)), q]
    return sigma * np.sqrt(np.abs(np.einsum("ki,ij,kj->k", g, np.linalg.inv(G.T @ G), g)))
""",
        "error of the mean height forgotten": [("1 / len(xy) + ", "")],
        "variance instead of standard deviation": [("sigma * np.sqrt(", "sigma**2 * (")],
        "x and y treated as independent": [("np.linalg.inv(d.T @ d)", "np.diag(1 / (d**2).sum(0))")],
        "queries not centred": [("xy - centre, q - centre", "xy - centre, q")],
    },
    "merge-scatter": {
        "sums of squares about the origin": [("Sa + Sb + np.outer(d, d) * (na * nb / n)",
            "Sa + na * np.outer(ma, ma) + Sb + nb * np.outer(mb, mb) - np.outer(na * ma + nb * mb, na * ma + nb * mb) / n")],
        "distance of the means forgotten": [(" + np.outer(d, d) * (na * nb / n)", "")],
        "wrong weight of that distance": [("(na * nb / n)", "n / 4")],
        "mean of the means": [("(nb / n)", "0.5")],
        "input changed in place": [("    return n, ma + d * (nb / n),", "    ma += d * (nb / n)\n    return n, ma,")],
        "two empty sets divide by zero": [("    if n == 0:\n        return a\n", "")],
    },
}
