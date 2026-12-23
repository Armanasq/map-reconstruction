"""Mistakes that the tests of Chapter 38's programming exercises have to catch (docs/tools/check_exercises.py)."""

MUTANTS = {
    "ch38-tilt": {
        "the two poses exchanged": [("    away = q", "    true, believed = believed, true\n    away = q")],
        "the beam turned with the believed pose": [("beam @ true[1].T", "beam @ believed[1].T")],
        "the turn applied the wrong way": [("beam @ true[1].T", "beam @ true[1]")],
        "the direction seen from the true place": [("beam = away / r[:, None]", "beam = (q - true[0]) / np.linalg.norm(q - true[0], axis=1)[:, None]")],
        "the shift alone, without the slant": [("t - r)", "((q - true[0]) * d).sum(1) - r)")],
        "the noise of one of the two ranges": [("np.sqrt(2) * sigma", "sigma")],
        "both errors added": [("np.sqrt(2) * sigma", "2 * sigma")],
        "a difference of either sign": [("(margin(r) - (t - r))", "(margin(r) - np.abs(t - r))")],
        "the probability of the opposite": [("norm.sf(", "norm.cdf(")],
        "a margin of 15 cm at any range": [("margin(r)", "0.15")],
        "the normal must face the sensor": [("np.where(t > 0, t, np.inf)", "np.where(toward < 0, t, np.inf)")],
        "one shift for all: the distance to the wall": [("t = (n * (q - true[0])).sum(1) / toward", "t = np.abs((n * (q - true[0])).sum(1))")],
    },
    "ch38-verdict": {
        "two standard deviations for any number of blocks": [("stats.t.ppf(0.975, m - 1)", "1.96")],
        "every point independent": [("np.sqrt(((e[0] - e[1]) ** 2).sum() * m / (m - 1))", "np.sqrt(sum(p * (1 - p) / sum(t[b][0] for b in both) for p, t in zip(share, (cross, control))))")],
        "the two errors not paired": [("((e[0] - e[1]) ** 2).sum()", "(e[0] ** 2 + e[1] ** 2).sum()")],
        "all blocks of each table": [("both = sorted(set(cross) & set(control))\n    m = len(both)", "both = sorted(set(cross) & set(control))\n    m = len(both)\n    cross, control = ({b: t.get(b, (0, 0)) for b in set(cross) | set(control)} for t in (cross, control))\n    both = sorted(cross) if m > 1 else both")],
        "a change too small to matter reported": [("    elif -wanted < low and high < wanted:\n        says = \"no change\"\n    else:\n        says = \"change\" if low > 0 or high < 0 else \"cannot say\"", "    elif low > 0 or high < 0:\n        says = \"change\"\n    else:\n        says = \"no change\" if -wanted < low and high < wanted else \"cannot say\"")],
        "no change whenever zero is possible": [("else \"cannot say\"\n", "else \"no change\"\n")],
        "the middle of the interval against the wish": [("-wanted < low and high < wanted", "abs(d) < wanted")],
        "only more flags count": [("low > 0 or high < 0", "low > 0")],
        "an answer from few blocks": [("m < least", "m < 2")],
        "one block without a refusal": [("if m < 2:", "if m < 1:"), ("m / (m - 1)", "m / max(m - 1, 1)"), ("0.975, m - 1", "0.975, max(m - 1, 1)")],
        "the error of a mean of blocks forgotten": [("m / (m - 1)", "m")],
        "one side of the interval": [("0.975", "0.95")],
    },
}
