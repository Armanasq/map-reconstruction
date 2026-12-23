"""Mistakes that the tests of Chapter 8's programming exercises have to catch (docs/tools/check_exercises.py)."""
MUTANTS = {
    "allan-float": {
        "converted after the sum": [("x = np.asarray(x, dtype=np.float64)", "x = np.asarray(x)"), ("np.cumsum(x - x.mean())", "np.cumsum(x).astype(float)")],
        "the half forgotten": [("np.mean(step**2) / 2", "np.mean(step**2)")],
        "windows that do not overlap": [("step = mean[m:] - mean[:-m]", "step = np.diff(mean[::m])")],
        "neighbouring starts in place of neighbouring windows": [("step = mean[m:] - mean[:-m]", "step = mean[1:] - mean[:-1]")],
        "NaN one window too early": [("if 2 * m > len(x)", "if 2 * m >= len(x)")],
        "no NaN for long windows": [("if 2 * m > len(x)", "if False")],
    },
    "coning": {
        "plain sum": [("return total[:, -1] + correction", "return total[:, -1]")],
        "half forgotten": [("0.5 * np.cross", "np.cross")],
        "order of the cross product": [("np.cross(before, beta[:, 1:])", "np.cross(beta[:, 1:], before)")],
        "only neighbouring turns": [("before = total[:, :-1]", "before = beta[:, :-1]")],
        "correction from first and last turn": [("np.cross(before, beta[:, 1:]).sum(axis=1)", "np.cross(beta[:, 0], beta[:, -1])")],
        "sum runs over the messages": [("total = np.cumsum(beta, axis=1)", "total = np.cumsum(beta, axis=0)")],
    },
    "bias-walk": {
        "formulas of the white noise": [("t**5 / 20", "t**3 / 3"), ("t**7 / 252", "t**5 / 20")],
        "constant bias": [("t**5 / 20", "t**4 / 4"), ("t**7 / 252", "t**6 / 36")],
        "integral of the square root": [("t**7 / 252", "t**7 / 36")],
        "errors added instead of variances": [("np.sqrt(from_acc + from_gyro)", "np.sqrt(from_acc) + np.sqrt(from_gyro)")],
        "gravity forgotten": [("(g * gyro_walk) ** 2", "gyro_walk**2")],
        "variance returned": [("np.sqrt(from_acc + from_gyro)", "from_acc + from_gyro")],
    },
}
