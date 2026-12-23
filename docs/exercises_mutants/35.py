"""Mistakes that the tests of Chapter 35's programming exercises have to catch (docs/tools/check_exercises.py)."""

MUTANTS = {
    "ch35-doubt": {
        "the half depth without a question": [("np.where(last - first <= width, half, np.nan)", "half")],
        "the first bin edge after the light has gone, not interpolated": [("f = (np.log(1 - share) - a) / np.where(k > 0, b - a, 1)", "f = 1.0")],
        "interpolated on T and not on its logarithm": [
            ("a, b = np.log(T[r, k - 1]), np.log(np.maximum(T[r, k], 1e-300))", "a, b = T[r, k - 1], T[r, k]"),
            ("(np.log(1 - share) - a)", "(1 - share - a)"),
        ],
        "the logarithm of no light": [("np.log(np.maximum(T[r, k], 1e-300))", "np.log(T[r, k])")],
        "a ray that is never stopped answers with its first edge": [("return np.where(k > 0, z, np.nan)", "return np.where(k > 0, z, edges[:, 0])")],
        "only the near side is asked": [("last - first <= width", "half - first <= width")],
        "only the far side is asked": [("last - first <= width", "last - half <= width")],
        "a quarter on either side": [("(0.1, 0.5, 0.9)", "(0.25, 0.5, 0.75)")],
        "the middle of the two ranges": [("width, half, np.nan)", "width, (first + last) / 2, np.nan)")],
    },
    "ch35-fog": {
        "the bin with itself forgotten": [("w * away + w**2 * d / 3", "w * away"), ("2 * away + 2 * w * d / 3", "2 * away")],
        "a half and not a third": [("w**2 * d / 3", "w**2 * d / 2"), ("2 * w * d / 3", "w * d")],
        "each pair once": [("before + behind", "before")],
        "the derivative of a sum that is not a square": [("2 * away + 2 * w * d / 3", "away + w * d / 3")],
        "squared distances": [
            ("before = t * W - M", "Q = np.cumsum(w * t**2, axis=1)\n    before = t**2 * W - 2 * t * M + Q"),
            ("behind = (M[:, -1:] - M) - t * (W[:, -1:] - W)", "behind = t**2 * (W[:, -1:] - W) - 2 * t * (M[:, -1:] - M) + Q[:, -1:] - Q"),
        ],
        "the weights normalised": [("W, M = np", "w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)\n    W, M = np")],
        "the derivative by the weights returned": [("return D, g", "return D, by_weight")],
        "the shadow on the bins behind forgotten": [("return D, g", "return D, T[:, 1:] * d * by_weight")],
        "every pair of bins one after the other": [("    away = before + behind", "    away = np.zeros_like(w)\n    for i in range(w.shape[1]):\n        away[:, i] = (w * np.abs(t - t[:, i : i + 1])).sum(1)\n    before = away")],
    },
}
