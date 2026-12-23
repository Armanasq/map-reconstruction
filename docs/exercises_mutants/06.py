"""Mistakes that the tests of Chapter 6's programming exercises have to catch (docs/tools/check_exercises.py)."""
MUTANTS = {
    "cast-room": {
        "walls behind the sensor count": [("(r > 0) & (r <= reach)", "np.abs(r) <= reach")],
        "distance without its sign": [("r = (d - n @ o) / along", "r = np.abs((d - n @ o) / along)")],
        "no limit of range": [("(r > 0) & (r <= reach)", "r > 0")],
        "sensor always at the origin": [("d - n @ o", "d")],
        "turned the wrong way": [("u @ R.T @ n.T", "u @ R @ n.T")],
        "last wall instead of the nearest": [("r.min(2)", "np.where(np.isfinite(r), r, -1).max(2)")],
        "sine and cosine of the elevation exchanged": [("[np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]",
            "[np.sin(e) * np.cos(a), np.sin(e) * np.sin(a), np.cos(e)]")],
        "divides by zero beside a wall": [("    along = np.where(along == 0, 1e-300, along)\n", "")],
    },
    "pair-noise": {
        "centred on the median of the patch": [("    order = ", "    c = {q: np.median(res[patch == q]) for q in np.unique(patch)[:2000]}\n"
            "    r = np.array([x - c[q] for x, q in zip(res, patch) if q in c])\n    return 1.4826 * np.median(np.abs(r))\n    order = ")],
        "root mean square of the differences": [("1.4826 * np.median(np.abs(d))", "np.sqrt(np.mean(d**2))")],
        "square root of 2 forgotten": [(" / np.sqrt(2)", "")],
        "median not scaled to a standard deviation": [("1.4826 * ", "")],
        "differences across patches": [("[np.diff(patch[order]) == 0]", "")],
        "patches not sorted": [("np.argsort(patch, kind=\"stable\")", "np.arange(len(patch))")],
    },
}
