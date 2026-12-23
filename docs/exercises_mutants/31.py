"""Mistakes that the tests of Chapter 31's programming exercises have to catch (docs/tools/check_exercises.py)."""

MUTANTS = {
    "ch31-wall-sums": {
        "the origin is left where it is": [("near[:3, 3] = -(X[0] @ M[0])[:3, 3] / M[0, 3, 3]", "pass")],
        "mean not taken off": [(" - np.outer(mean, mean)", "")],
        "sweeps count equally": [("moved = Y @ M @ np.swapaxes(Y, 1, 2)", "moved = Y @ (M / M[:, 3:, 3:]) @ np.swapaxes(Y, 1, 2)")],
        "sum instead of mean": [("total[:3, :3] / n - np.outer(mean, mean)", "total[:3, :3] - n * np.outer(mean, mean)")],
        "largest eigenvalue": [("size[0]", "size[-1]")],
        "the factor 2 forgotten": [("2 * slope / n", "slope / n")],
        "slope not divided by the number": [("2 * slope / n", "2 * slope")],
        "slope with the wrong sign": [("2 * slope / n", "-2 * slope / n")],
        "turning with the wrong sign": [("np.cross(b[:, :3], seen[:, :3])", "np.cross(seen[:, :3], b[:, :3])")],
        "slope for a step on the left": [("b[:, 3:] * seen[:, :3], np", "b[:, 3:] * plane[:3], np")],
        "no derivative for the turn": [("np.cross(b[:, :3], seen[:, :3])", "0 * b[:, :3]")],
        "moved the wrong way": [("moved = Y @ M @ np.swapaxes(Y, 1, 2)", "moved = np.swapaxes(Y, 1, 2) @ M @ Y")],
    },
    "ch31-width": {
        "returns counted as independent": [("        A = np.einsum(\"nki,nkj->ij\", B, B) / n\n        mean += np.trace(A)\n        variance += 2 * np.trace(A @ A)\n",
                                            "        for b in B:\n            A = b.T @ b / n\n            mean += np.trace(A)\n            variance += 2 * np.trace(A @ A)\n")],
        "sweeps counted equally": [("B, B) / n", "B, B) / len(q) / len(clouds)")],
        "shift and turn separately": [("        mean += np.trace(A)\n", "        A[:3, 3:] = A[3:, :3] = 0\n        mean += np.trace(A)\n")],
        "every direction of a turn moves a point": [("        mean += np.trace(A)\n", "        A[3:, 3:] = np.eye(3) * tau**2 * np.sum(q**2) / n\n        mean += np.trace(A)\n")],
        "variance without the 2": [("2 * np.trace(A @ A)", "np.trace(A @ A)")],
        "trace squared instead of the trace of the square": [("np.trace(A @ A)", "np.trace(A) ** 2")],
        "variance returned as scatter": [("float(np.sqrt(variance))", "float(variance)")],
        "scatters added": [("variance += 2 * np.trace(A @ A)", "variance = (np.sqrt(variance) + np.sqrt(2 * np.trace(A @ A))) ** 2")],
        "points taken from their middle": [("    for q in clouds:\n", "    for q in clouds:\n        q = q - q.mean(axis=0)\n")],
        "relative scatter": [("float(np.sqrt(variance))", "float(np.sqrt(variance) / mean)")],
    },
}
