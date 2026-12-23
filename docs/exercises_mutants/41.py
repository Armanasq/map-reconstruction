"""Mistakes that the tests of Chapter 41's programming exercises have to catch (docs/tools/check_exercises.py)."""
MUTANTS = {
    "yaw-only": {
        "the rigid fit": "import numpy as np\nfrom recon3d.metrics import fitted\ndef fitted_yaw(G, T):\n    return fitted(G, T)\n",
        "heading read off the rigid fit": [("    t = np.arctan2(sine, cosine)\n", "    U, _, Vt = np.linalg.svd(g.T @ p)\n    Q = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt\n    t = np.arctan2(Q[1, 0], Q[0, 0])\n")],
        "turn the other way": [("np.arctan2(sine, cosine)", "np.arctan2(-sine, cosine)")],
        "arctan of the quotient": [("np.arctan2(sine, cosine)", "np.arctan(sine / cosine)")],
        "height not shifted": [("return p @ R.T + a.mean(0)", "return p @ R.T + a.mean(0) * [1, 1, 0] + b.mean(0) * [0, 0, 1]")],
        "turned about the origin": [("a - a.mean(0), b - b.mean(0)", "a, b"), ("return p @ R.T + a.mean(0)", "return p @ R.T")],
        "heading of the first pose": [("np.arctan2(sine, cosine)", "np.arctan2(*(G[0] @ np.linalg.inv(T[0]))[[1, 0], 0])")],
    },
    "same-poses": {
        "paired by their place in the list": [("    gap, j = cKDTree(b).query(a)\n    back = cKDTree(a).query(b)[1]\n    i = np.flatnonzero((back[j] == np.arange(len(a))) & (gap <= tolerance))\n", "    i = np.arange(min(len(a), len(b)))\n    j = i\n")],
        "one time used several times": [("(back[j] == np.arange(len(a))) & ", "")],
        "no limit on the distance": [(" & (gap <= tolerance)", "")],
        "equal times only": [("gap <= tolerance", "gap == 0")],
        "parts exchanged": [("return len(i), values, rms(e1) - rms(e2) - values", "return len(i), rms(e1) - rms(e2) - values, values")],
        "whole difference reported as values": [("    values = rms(e1[i]) - rms(e2[j[i]])", "    values = rms(e1) - rms(e2)")],
        "mean in place of RMS": [("np.sqrt(np.mean(np.square(e)))", "np.mean(e)")],
        "second list in the wrong order": [("e2[j[i]]", "e2[: len(i)]")],
    },
    "count-failures": {
        "failures dropped": [("    use = a != b  # false where both are infinite", "    use = (a != b) & np.isfinite(a) & np.isfinite(b)")],
        "failure as the best result": [("np.where(np.isnan(a), np.inf, a), np.where(np.isnan(b), np.inf, b)", "np.where(np.isnan(a), -np.inf, a), np.where(np.isnan(b), -np.inf, b)")],
        "signs without ranks": [("np.round(2 * rankdata(np.abs(d))).astype(int)", "np.full(len(d), 2)")],
        "one direction only": [("abs(2 * twice[d > 0].sum() - total)", "2 * twice[d > 0].sum() - total")],
        "more uneven, not at least as uneven": [("uneven >= abs", "uneven > abs")],
        "ties broken by their place": [("rankdata(np.abs(d))", "rankdata(np.abs(d), method='ordinal')")],
        "half ranks cut off": [("np.round(2 * rankdata(np.abs(d))).astype(int)", "2 * rankdata(np.abs(d)).astype(int)")],
        "equal walks kept": [("use = a != b  # false where both are infinite", "use = np.isfinite(a) | np.isfinite(b)")],
    },
}
