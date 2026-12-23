"""Mistakes that the tests of Chapter 39's programming exercises have to catch (docs/tools/check_exercises.py)."""
MUTANTS = {
    "picked-corners": {
        "fit to all marks": [("    found = []\n", "    T = kabsch(p, q)\n    return T, np.linalg.norm(moved(T) - q, axis=1) < tolerance\n    found = []\n")],
        "the best answer, undecided or not": [("if count == most and apart > 2 * tolerance:", "if False:")],
        "a line is good enough": [("np.linalg.norm(away, axis=1).max() < line", "np.linalg.norm(away, axis=1).max() < 1e-3")],
        "never fitted to more than three marks": [("range(5)", "range(1)")],
        "three marks are enough": [("        if new.sum() >= 4 and", "        if new.sum() >= 3 and")],
        "undecided whenever two triples differ": [("if count == most and apart > 2 * tolerance:", "if apart > 0.01:")],
        "second place counts too": [("if count == most and", "if count >= most - 1 and")],
        "from q to p": [("return T, agree", "return np.linalg.inv(T), agree")],
    },
    "accused-pair": {
        "factors in the wrong order": [("get(c, a) @ get(b, c) @ get(a, b)", "get(a, b) @ get(b, c) @ get(c, a)")],
        "stored direction ignored": [("else inv(pairs[b, a])", "else pairs[b, a]")],
        "pairs of good cycles stay accused": [(" - good)", ")")],
        "every pair of a failed cycle": [("set.intersection(*bad)", "set.union(*bad)")],
        "distance only": [(" or angle > degrees:", ":")],
        "angle only": [("np.linalg.norm(around[:3, 3]) > metres or ", "")],
        "missing pairs taken as the identity": [("        return pairs[a, b] if (a, b) in pairs else inv(pairs[b, a])", "        return pairs[a, b] if (a, b) in pairs else inv(pairs.get((b, a), np.eye(4)))"), ("        if not all(frozenset(s) in known for s in sides):\n            continue\n", "")],
        "names in the order of the walks": [("return (a, b) if (a, b) in pairs else (b, a)", "return (min(a, b), max(a, b))")],
    },
    "lost-clouds": {
        "as given": '''import numpy as np
def positions_at(t, x, when, max_gap=1.0):
    j = np.clip(np.searchsorted(t, when), 1, len(t) - 1)
    i = j - 1
    ok = (when >= t[0]) & (when <= t[-1]) & (t[j] - t[i] <= max_gap)
    w = (when - t[i]) / (t[j] - t[i])
    out = x[i] + w[:, None] * (x[j] - x[i])
    out[~ok] = np.nan
    return out
''',
        "exact comparison": [("<= 1e-5", "== 0")],
        "a millisecond counts as the same time": [("<= 1e-5", "<= 1e-3")],
        "gaps bridged": [(" & (gap <= max_gap)", "")],
        "nearest pose for every time": [("out[stored] = x[near[stored]]", "out = x[near]")],
        "only the pose after the gap": [("np.where(np.abs(when - t[left]) < np.abs(when - t[right]), left, right)", "right")],
        "the other side of searchsorted": [("np.searchsorted(t, when)", "np.searchsorted(t, when, side='right')"), ("    stored = np.abs(when - t[near]) <= 1e-5\n    out[stored] = x[near[stored]]\n", "")],
        "single precision": [("    right = np.clip(", "    t, when = t.astype(np.float32), when.astype(np.float32)\n    right = np.clip(")],
    },
}
