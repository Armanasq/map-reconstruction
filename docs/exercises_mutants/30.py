"""Mistakes that the tests of Chapter 30's programming exercises have to catch (docs/tools/check_exercises.py)."""

MUTANTS = {
    "ch30-all-pairs": {
        "correlation the other way round": [("F[a], F.conj()", "F[a].conj(), F"), ("M[a] * M.conj()", "M[a].conj() * M")],
        "counts turned the other way": [("M[a] * M.conj()", "M[a].conj() * M")],
        "convolution instead of correlation": [("F[a], F.conj()", "F[a], F")],
        "divides by all sectors": [("total / np.maximum(count, 1)", "total / sectors")],
        "columns not of length one": [("unit = places / np.where(length > 0, length, 1)[:, None]", "unit = places")],
        "whole descriptors of length one": [("unit = places / np.where(length > 0, length, 1)[:, None]", "unit = places / np.maximum(np.linalg.norm(places, axis=(1, 2), keepdims=True), 1e-9)")],
        "compares any two columns": [("count >= 3", "count >= 1")],
        "transform along the rings": [("np.fft.rfft(unit, axis=2)", "np.fft.rfft(unit.transpose(0, 2, 1), axis=2)")],
        "only shift 0": [("mean.argmax(axis=1)", "0 * mean.argmax(axis=1)")],
        "similarity instead of distance": [("1 - mean[np", "mean[np")],
        "the loop it should replace": """
import numpy as np
from recon3d.graph import place_distance as f
def compare_all(places):
    both = [[f(a, b) for b in places] for a in places]
    return np.array([[d for d, _ in r] for r in both]), np.array([[s for _, s in r] for r in both])
""",
    },
    "ch30-first-loop": {
        "no adjoint": [("C = A @ C @ A.T + ", "C = C + ")],
        "the adjoint of the step, not of its inverse": [("invert(X[k + 1]) @ X[k])", "invert(X[k]) @ X[k + 1])")],
        "adjoint transposed": [("A @ C @ A.T", "A.T @ C @ A")],
        "sigmas not squared": [("np.diag(np.square(sigma))", "np.diag(sigma)")],
        "the whole walk before i counts too": [("range(i, j)", "range(0, j)")],
        "one step missing": [("range(i, j)", "range(i, j - 1)")],
        "the loop's own error forgotten": [("C + np.diag(np.square(loop_sigma))", "C + 1e-12 * np.eye(6)")],
        "only the diagonal": [("np.linalg.solve(C + ", "np.linalg.solve(np.diag(np.diag(C)) + ")],
        "Z the wrong way round": [("log(invert(Z) @ ", "log(Z @ ")],
        "misfit against the pose of i seen from j": [("invert(X[i]) @ X[j])\n    return", "invert(X[j]) @ X[i])\n    return")],
        "square root of the sum": [("return float(e @ np.linalg.solve(C + np.diag(np.square(loop_sigma)), e))", "return float(np.sqrt(e @ np.linalg.solve(C + np.diag(np.square(loop_sigma)), e)))")],
        "distance only": [("    return float(", "    e, C = e * [1, 1, 1, 0, 0, 0], C\n    return float(")],
    },
    "ch30-agreeing": {
        "compares claim and odometry, one by one": """
import numpy as np
from recon3d.graph import log
def agreeing(X, loops, metres=0.5, degrees=5.0):
    e = [log(np.linalg.inv(Z) @ np.linalg.inv(X[i]) @ X[j]) for i, j, Z in loops]
    return [k for k, x in enumerate(e) if np.linalg.norm(x[:3]) < metres and np.linalg.norm(x[3:]) < np.radians(degrees)]
""",
        "everything that agrees with something in the set": [("    grow([], list(range(n)))\n    return best", "    from scipy.sparse.csgraph import connected_components\n    label = connected_components(ok)[1]\n    return np.flatnonzero(label == np.bincount(label).argmax()).tolist()")],
        "everybody who agrees with the most popular one": [("    grow([], list(range(n)))\n    return best", "    k = int(ok.sum(1).argmax())\n    return sorted({k, *np.flatnonzero(ok[k]).tolist()})")],
        "greedy, in the order given": [("        while left and len(chosen) + len(left) > len(best):", "        if left:")],
        "the second loop forwards": [("@ invert(Y) @", "@ Y @")],
        "without the pieces of odometry": [("Z @ (invert(X[j]) @ X[q]) @ invert(Y) @ (invert(X[p]) @ X[i])", "Z @ invert(Y)")],
        "the pieces of odometry backwards": [("(invert(X[j]) @ X[q])", "(invert(X[q]) @ X[j])"), ("(invert(X[p]) @ X[i])", "(invert(X[i]) @ X[p])")],
        "ignores the turn": [("near and np.linalg.norm(e[3:]) < np.radians(degrees)", "near")],
        "ignores the distance": [("near and np.linalg", "np.linalg")],
        "degrees taken for radians": [("np.radians(degrees)", "degrees")],
        "stops too early": [("len(chosen) + len(left) > len(best)", "len(left) > len(best)")],
    },
}
