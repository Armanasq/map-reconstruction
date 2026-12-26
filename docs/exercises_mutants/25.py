MUTANTS = {"change": {
    "cut one too early": [("return best + 1,", "return best,")],
    "forgets the likelihood of one share": [(" - ll(total, n)\n", "\n")],
    "the second part gets the share of the first": [("ll(total - h, n - before)", "ll(h, before)")],
    "counts stops only": [("xlogy(h, h / n) + xlogy(n - h, (n - h) / n)", "xlogy(h, h / n)")],
    "always reports a cut": [("gain.max() <= 1e-9", "False")],
}}
