import numpy as np
import labs.ch22.firing_model as Z
import labs.ch23.batch as B


def peak_of(r0, r1, h0, h1):
    return B.peaks_with_grad([r0, r1], [h0, h1], [{}, {}], [{}, {}])[0][0][0]


def test_merged_peak_derivative_matches_finite_differences():
    # pulse 0 moves with a (dr/da = 1); pulse 1's log height moves with a (dlnh/da = 2)
    r0, r1, h0, h1 = 4.0, 4.2, 1.0, 3.0
    pk, _ = B.peaks_with_grad([r0, r1], [h0, h1], [{"a": 1.0}, {}], [{}, {"a": 2.0}])
    assert len(pk) == 1
    h = 1e-6
    num = (peak_of(r0 + h, r1, h0, h1 * np.exp(2 * h)) - peak_of(r0 - h, r1, h0, h1 * np.exp(-2 * h))) / (2 * h)
    assert abs(pk[0][2]["a"] - num) < 1e-6 * max(1.0, abs(num))


def test_isolated_pulses_are_their_own_peaks():
    pk, order = B.peaks_with_grad([9.0, 3.0], [1.0, 1.0], [{"x": 1.0}, {"y": 1.0}], [{}, {}])
    assert [p for p, *_ in pk] == [3.0, 9.0] and list(order) == [1, 0]
    assert pk[0][2] == {"y": 1.0} and pk[1][2] == {"x": 1.0}
    assert np.allclose(Z.echoes([3.0, 9.0], [1.0, 1.0]), [3.0, 9.0], atol=1e-12)


def test_prior_and_entropy_vanish_at_one_half():
    # E_q[log p(z)] + H(q) with p(z) = 1/2: log 1/2 + log 2 = 0 at eps = 1/2, and log 1/2 at eps = 0 or 1
    assert abs(B.prior_entropy(np.array([0.5, 0.5]))) < 1e-15
    assert abs(B.prior_entropy(np.array([1.0])) - np.log(0.5)) < 1e-12


def test_mean_range_by_hand():
    th = dict(kap=0.002, off=0.01, cinc=0.005)
    assert abs(B.mean_range(10.0, 0.5, th) - (10.02 + 0.01 + 0.005)) < 1e-15


def test_colours_separate_elements_that_share_a_firing():
    rng = np.random.default_rng(0)
    f = np.repeat(np.arange(400), 3); j = rng.integers(0, 120, len(f))
    col = B.colours(j, f, 120)
    for k in range(400):
        js = np.unique(j[f == k])
        assert len(np.unique(col[js])) == len(js)
