"""Mistakes that the tests of Chapter 21's programming exercises have to catch (docs/tools/check_exercises.py)."""
MUTANTS = {
    "fewer-rounds": {
        "plain EM": [("        after, there = one_round(jump)\n", "        after, there = jump, np.nan\n")],
        "jump taken without a look": [("if there >= height:", "if True:")],
        "keeps the jump when it is NaN": [("if there >= height:", "if not there < height:")],
        "second difference with the wrong sign": [("stretch**2 * v", "-(stretch**2) * v")],
        "forgets the factor two": [("2 * stretch * r", "stretch * r")],
        "stops at the first small gain in the likelihood": [("np.abs(one - x).max() > tol", "np.abs(one - x).max() > 1e-4")],
        "jump length upside down": [("np.linalg.norm(r) / max(np.linalg.norm(v), 1e-300)", "np.linalg.norm(v) / max(np.linalg.norm(r), 1e-300)")],
    },
    "how-many": {
        "the highest likelihood wins": [("price = max(3.5, np.log(len(d)))", "price = 0.0")],
        "one unit per parameter (AIC) is half of enough": [("price = max(3.5, np.log(len(d)))", "price = 1.0")],
        "price by the number of readings alone": [("max(3.5, np.log(len(d)))", "np.log(len(d))")],
        "price far too high": [("max(3.5, np.log(len(d)))", "len(d) / 2")],
        "always one surface": [("range(1, most + 1)", "range(1, 2)")],
        "stops at the first surface that does not pay": [("            best, found = score, np.sort(mu)\n", "            best, found = score, np.sort(mu)\n        else:\n            break\n")],
        "new surface at the mean of the readings": [("new = grid[np.argmax((on_grid / p[:, None]).sum(0))]", "new = d.mean()")],
        "no uniform part": [("share * k, 1]", "share * k * 1e-9, 1]")],
        "shares not fitted": [("share, mu = weight / weight.sum(), (r.T @ d / weight)[1:]", "mu = (r.T @ d / weight)[1:]")],
    },
    "histogram-fit": {
        "middle of the bin": [("x = total / n  #", "x = (b + 0.5) / BINS * 2 * BAND - BAND  #")],
        "readings on the upper edge lost": [("    at = cell * BINS + np.clip(b, 0, BINS - 1)", "    cell, d, b = cell[b < BINS], d[b < BINS], b[b < BINS]\n    at = cell * BINS + b")],
        "upper edge spills into the next voxel": [("np.clip(b, 0, BINS - 1)", "b"), ("return table + np.stack([count, total]).reshape(table.shape)", "return table + np.stack([count[: cells * BINS], total[: cells * BINS]]).reshape(table.shape)")],
        "a bin counts once, however full": [("r = n * e_step", "r = 1.0 * e_step")],
        "share over bins": [("r.sum() / n.sum()", "r.sum() / len(n)")],
        "only the last sweep": [("return table + np.stack", "return np.stack")],
        "the mean": [("    for _ in range(rounds):", "    for _ in range(0):")],
        "voxel without readings put at zero": [("np.where(seen > 0, seen, np.nan)", "np.maximum(seen, 1)")],
    },
}
