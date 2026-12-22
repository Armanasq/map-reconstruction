"""recon3d.occupancy, written in Chapter 17."""
import numpy as np
from labs.ch17 import carve
from recon3d.occupancy import CROSS, HIT, chance, logodds, tally


def test_sum_of_logodds_is_bayes_rule():
    p = 0.5
    for hit in (True, True, False, True):
        a, b = (0.7, 0.3) if hit else (0.4, 0.6)
        p = a * p / (a * p + b * (1 - p))
    assert np.isclose(chance(tally([True, True, False, True])[-1]), p) and np.isclose(chance(logodds(0.2)), 0.2)


def test_constants_and_forgetting_agree_with_the_lab():
    assert np.isclose(HIT, carve.LOCC) and np.isclose(CROSS, carve.LFREE)
    path = tally([True] * 600 + [False] * 2000, carve.LMIN, carve.LMAX)
    assert np.argmax(path[600:] < 0) + 1 == 9
