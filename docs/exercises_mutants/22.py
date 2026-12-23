"""Mistakes that the tests of Chapter 22's programming exercises have to catch (docs/tools/check_exercises.py)."""
MUTANTS = {
    "sum-first": {
        "threshold first, as in the chapter": "from recon3d.firing import events, detected, signals\nimport numpy as np\ndef events_sum_first(scene, pulse=0.5):\n    return events(scene, pulse=pulse)\n",
        "height of the strongest pulse only": [("np.sum(S * np.exp(", "np.max(S * np.exp(")],
        "sum of the signals, wherever they are": [("p = detected(np.sum(S * np.exp(-0.5 * ((x - r) / pulse) ** 2)))", "p = detected(np.sum(S))")],
        "all elements exist": [("p_there = np.prod(np.where(there, e, 1 - e))", "p_there = float(all(there))")],
        "third echo starts again": [("heard[1] + heard[2]]", "heard[1]]")],
        "one maximum decides for all": [("heard = (1 - p) * heard + p * one_more", "heard = np.array([1 - p, p, 0.0])")],
        "wrong width of the pulse": [("((x - r) / pulse)", "((x - r) / pulse / 2)")],
    },
    "missed-together": {
        "one group for everything": [("    total, both, expected = np.ones(1), 0, 0.0\n", "    total, both, expected = np.ones(1), 0, 0.0\n    group = np.zeros(len(first), int)\n")],
        "more than, not at least as many": [("total[both:]", "total[both + 1 :]")],
        "probability of exactly this number": [("total[both:].sum()", "total[both]")],
        "both tails": [("total[both:].sum()", "2 * total[both:].sum()")],
        "Poisson, as in Section 22.9": [("from scipy.stats import hypergeom", "from scipy.stats import hypergeom, poisson"), ("min(1.0, total[both:].sum())", "poisson.sf(both - 1, expected)")],
        "normal approximation": [("from scipy.stats import hypergeom", "from scipy.stats import hypergeom, norm"), ("min(1.0, total[both:].sum())", "norm.sf((both - expected) / np.sqrt(expected))")],
        "smallest p of the groups": [("total = np.convolve(total, chance)", "smallest = min(chance[int(np.sum(a & b)):].sum(), 1 if g == np.unique(group)[0] else smallest)"), ("min(1.0, total[both:].sum())", "smallest")],
        "fewer than expected counts too": [("total[both:]", "total[: both + 1]")],
    },
    "empty-firings": {
        "independent firings": [("rho = (both - miss**2) / (miss - miss**2)", "rho = 0.0")],
        "one spot takes all": [("    lost = miss * np.prod(after)", "    lost = miss")],
        "a chain in which only the last firing counts": [("np.prod(after)", "(both / miss) ** (empty - 1)")],
        "one factor too many": [("np.arange(1, empty)", "np.arange(1, empty + 1)")],
        "excess ratio taken as correlation": [("(both - miss**2) / (miss - miss**2)", "min(1, both / miss)")],
        "an empty firing without a surface is not certain": [("+ 1 - prior)", "+ (1 - prior) * (1 - miss))")],
        "probability of the data in place of the posterior": [("return prior * lost / (prior * lost + 1 - prior)", "return prior * lost")],
        "0/0 when places are dark or bright": [("    i = np.arange(1, empty)", "    i = np.arange(0, empty)"), ("    lost = miss * np.prod(after)", "    lost = np.prod(after)")],
    },
}
