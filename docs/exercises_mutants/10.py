"""Mistakes that the tests of Chapter 10's programming exercises have to catch (docs/tools/check_exercises.py)."""
MUTANTS = {
    "missing-sweeps": {
        "archive order": [("np.sort([float(m[1]) for m in found if m])", "np.array([float(m[1]) for m in found if m])")],
        "one missing sweep per gap": [("np.arange(1, steps[i]) / steps[i]", "np.array([0.5])")],
        "whole periods rounded down": [("np.round(gap / period)", "np.floor(gap / period)")],
        "nominal grid over the whole recording": [("    gap = np.diff(t)\n",
            "    k = np.round((t - t[0]) / period)\n    return np.setdiff1d(np.arange(k[-1]), k) * period\n    gap = np.diff(t)\n")],
        "other entries of the archive not skipped": [(" for m in found if m]", " for m in found]")],
        "nothing missing raises an error": [(" if at else np.zeros(0)", "")],
        "absolute times": [("t[i] - t[0] + ", "t[i] + ")],
    },
    "bracket-times": {
        "gaps not refused": [("inside & ((gap <= max_gap) | (s == 0) | (s == 1))", "inside")],
        "before and after the trajectory accepted": [("inside & (", "(")],
        "a pose next to a gap refused": [(" | (s == 0) | (s == 1)", "")],
        "last pose refused": [("tq <= ts[-1]", "tq < ts[-1]")],
        "index runs over the end": [("np.clip(np.searchsorted(ts, tq, side=\"right\") - 1, 0, len(ts) - 2)", "np.searchsorted(ts, tq, side=\"right\") - 1")],
        "two poses at one time divide by zero": [("np.where(gap > 0, gap, 1.0)", "gap")],
        "nearest pose instead of the one before": [("np.searchsorted(ts, tq, side=\"right\") - 1", "np.abs(ts[None] - tq[:2000, None]).argmin(1)")],
    },
}
