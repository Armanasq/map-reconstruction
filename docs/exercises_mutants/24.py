"""Mistakes that the tests of Chapter 24's programming exercises have to catch (docs/tools/check_exercises.py)."""
MUTANTS = {
    "scale-from-poses": {
        "poses always exact": [("    if pose_sd == 0:", "    if True:")],
        "any zero eigenvalue loses everything": [("lost = np.any(np.abs(vector[:2, flat]) > 1e-6, axis=1)", "lost = np.full(2, flat.any())")],
        "lost directions passed over (a pseudo-inverse)": [("return np.where(lost, np.inf, np.sqrt(var) / size[:2])", "return np.sqrt(var) / size[:2]")],
        "plain inverse": [("    size = np.sqrt(np.diag(F))\n", "    return np.sqrt(np.abs(np.diag(np.linalg.pinv(F, rcond=1e-30)))[:2])\n    size = np.sqrt(np.diag(F))\n")],
        "standard deviation in place of its square": [("1 / pose_sd**2", "1 / pose_sd")],
        "known positions of the walls": [("    shift = np.arange(", "    F[range(2, 2 + W), range(2, 2 + W)] += 1e9\n    shift = np.arange(")],
        "one shift for all sweeps": [("    F = X.T @ X / sigma**2\n", "    if pose_sd > 0:\n        X = np.c_[X[:, : 2 + W], X[:, 2 + W :: 2].sum(1), X[:, 3 + W :: 2].sum(1)]\n    F = X.T @ X / sigma**2\n")],
        "diagonal of the information inverted": [("    flat = value < 1e-12 * value[-1]\n", "    return 1 / size[:2]\n    flat = value < 1e-12 * value[-1]\n")],
        "error of kappa left in scaled units": [("np.sqrt(var) / size[:2]", "np.sqrt(var)")],
    },
    "scale-between": {
        "as given": [("    A, B, C =", "    return np.sum(a * b) / np.sum(b * b)\n    A, B, C =")],
        "all noise put on b": [("    A, B, C =", "    return np.sum(a * a) / np.sum(a * b)\n    A, B, C =")],
        "ratio of the lengths": [("    A, B, C =", "    return np.sqrt(np.sum(a * a) / np.sum(b * b))\n    A, B, C =")],
        "mean of the ratios": [("    A, B, C =", "    return np.mean(np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1))\n    A, B, C =")],
        "noise taken as equal": [("    A, B, C =", "    sd_a = sd_b = 1.0\n    A, B, C =")],
        "noise levels exchanged": [("    A, B, C =", "    sd_a, sd_b = sd_b, sd_a\n    A, B, C =")],
        "only one form of the root": [("    if p > 0:  # two forms of one root: take the one that adds equal signs\n        return 2 * sd_a**2 * C / (p + root)\n", "")],
        "the other root": [("(p + root)", "(p - root)")],
    },
    "five-visits": {
        "usual weighted mean": [("    if spread(0.0)[2] > k - 1:", "    if False:"), ("student.ppf(0.975, k - 1)", "1.96"), ("q / (k - 1) / w.sum()", "1.0 / w.sum()")],
        "normal multiplier in place of Student's": [("student.ppf(0.975, k - 1)", "1.96")],
        "k in place of k - 1 degrees of freedom": [("student.ppf(0.975, k - 1)", "student.ppf(0.975, k)")],
        "tau left out of the weights": [("mu, w, q = spread(tau)", "mu, w, q = spread(0.0)")],
        "smallest and largest value as interval": [("return mu, mu - half, mu + half, tau", "return mu, value.min(), value.max(), tau")],
        "spread of the values, errors ignored": [("return mu, mu - half, mu + half, tau", "return mu, mu - half, mu + half, value.std(ddof=1)")],
        "variance returned": [("mu + half, tau", "mu + half, tau**2")],
        "standard deviation, not that of the mean": [("q / (k - 1) / w.sum()", "k * q / (k - 1) / w.sum()")],
    },
}
