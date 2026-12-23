"""Mistakes that the tests of Chapter 9's programming exercises have to catch (docs/tools/check_exercises.py)."""
MUTANTS = {
    "robust-rotation": {
        "plain fit": [("range(50)", "range(1)"), ("    for _ in range(5):", "    return rotation_between(a, b)\n    for _ in range(5):")],
        "drops the worst tenth, as in Section 9.1": [("    w = np.ones(len(a))\n", "    off = np.linalg.norm(a - b @ rotation_between(a, b).T, axis=1)\n    return rotation_between(a, b, (off < np.quantile(off, 0.9)).astype(float))\n    w = np.ones(len(a))\n")],
        "stops after the sum of distances": [("    for _ in range(5):", "    return rotation_between(a, b, w)\n    for _ in range(5):")],
        "threshold too tight": [("off < 4 * scale", "off < 1.2 * scale")],
        "threshold that keeps the wrong pairs": [("off < 4 * scale", "off < 4000 * scale")],
        "starts dropping pairs from the plain fit": [("range(50)", "range(1)")],
        "divides by zero without noise": [("1 / np.maximum(off, 1e-12)", "1 / (off * (off > 1e-9))")],
        "first sensor and second exchanged": [("    return X\n", "    return X.T\n")],
    },
    "any-delay": {
        "whole samples only": [("(shifts[i] + part)", "shifts[i]")],
        "sign of the delay": [("(shifts[i] + part)", "-(shifts[i] + part)")],
        "parabola on the wrong side": [("(shifts[i] + part)", "(shifts[i] - part)")],
        "means left in, overlap ignored": [("p, q = p - p.mean(), q - q.mean()", "pass"), ("p @ q / np.sqrt((p @ p) * (q @ q))", "p @ q / n")],
        "one axis in place of the size": [("np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)", "a[:, 2], b[:, 2]")],
        "record taken as periodic": '''import numpy as np
def find_delay(a, b, rate, longest):
    x, y = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    x, y = x - x.mean(), y - y.mean()
    c = np.fft.irfft(np.conj(np.fft.rfft(x)) * np.fft.rfft(y), len(x))
    m = int(longest * rate)
    s = np.arange(-m, m + 1)
    i = 1 + np.argmax(c[s[1:-1]])
    l, t, r = c[s[i - 1]], c[s[i]], c[s[i + 1]]
    return (s[i] + 0.5 * (l - r) / (l - 2 * t + r)) / rate
''',
    },
    "blind-directions": {
        "compares with machine precision": [("size < 1", "size < 1e-12 * size[0]")],
        "units not scaled": [("design(b, db) * tolerance / sigma", "design(b, db) / sigma")],
        "divides by the tolerance": [("* tolerance / sigma", "/ tolerance / sigma")],
        "noise forgotten": [("* tolerance / sigma", "* tolerance")],
        "returns the determined ones": [("Vt[size < 1]", "Vt[size >= 1]")],
        "columns of V in place of rows": [("Vt[size < 1]", "Vt.T[size < 1]")],
        "fewer equations than unknowns": [("    A = np.vstack([A, np.zeros((7, 7))])\n", "")],
        "single unknowns only": [("return Vt[size < 1]", "return np.eye(7)[np.linalg.norm(A, axis=0) < 1]")],
    },
}
