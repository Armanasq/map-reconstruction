import numpy as np
import labs.ch20.obs as O


def test_region_picks_densest_block():
    """The 2 x 2 block with the largest sum wins, even when the single densest square lies outside it."""
    cnt = {(0, 0): 10, (0, 1): 10, (1, 0): 10, (1, 1): 10, (5, 5): 35}
    assert sorted(O.region(cnt)) == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_median_from_histogram():
    h = np.zeros(len(O.BINS) - 1); h[40] = 7                                   # every error in [10.00, 10.25) mm
    assert O.median_from(h) == 10.125
    assert np.isnan(O.median_from(np.zeros_like(h)))


def test_count_filter_counts_sweeps_not_returns():
    """A 10 cm voxel with many returns from two sweeps is removed; one with a return from each of three sweeps is kept."""
    P = np.array([[0.01, 0.01, 0.01]] * 6 + [[1.01, 0.01, 0.01]] * 3)
    s = np.array([0, 0, 0, 1, 1, 1, 0, 1, 2])
    assert O.count_ok(P, s).tolist() == [False] * 6 + [True] * 3


def test_curve_slope_and_area_of_known_laws():
    """Medians that follow n^-1/2 exactly give slope -0.5 with zero spread; a constant curve has area equal to it."""
    sweeps = {k: 6400 // k for k in O.LEVELS}
    for law, slope, area in ((lambda n: 100 / np.sqrt(n), -0.5, None), (lambda n: 7.0 + 0 * n, 0.0, 7.0)):
        s = {}
        for k in O.LEVELS:
            for j in range(O.NOFF):
                m = float(law(sweeps[k])); s[("c", k, j)] = dict(median_mm=m, precision=1.0, recall=1.0, returns=1, _bm=np.full(5, m))
        c = O.curve(s, "c", sweeps)
        assert abs(c["slope"] - slope) < 1e-12 and c["slope_se"] < 1e-12
        if area is not None:
            assert abs(c["area_mm"] - area) < 1e-12
