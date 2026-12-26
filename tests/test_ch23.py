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


def test_compiled_pass_and_element_search_agree_with_the_reference():
    # every 100th firing of the small scene: the same terms and gradients as batch.py's Python, a pruned pass gives the
    # same sums, and after element steps the terms kept per firing are those of a fresh pass
    from concurrent.futures import ThreadPoolExecutor
    import labs.ch23.quick as Q
    rng = np.random.default_rng(5); P, off, tr, pl = B.scene(rng); o, u = (x[::100] for x in B.firings(True))
    th = dict(d=tr["d"], lb=tr["lb"], lt=tr["lt"], **B.TRUTH); B._init(P, off, pl, o, u, None); obs = B.simulate(o, u, th, tr["z"], rng)
    B._init(P, off, pl, o, u, obs); Q._C.clear(); eps = np.where(tr["z"], 0.99, 0.01); ref = B._chunk((0, len(o), th, eps, True))
    with ThreadPoolExecutor(2) as pool:
        S, A = Q.epass(pool, th, eps, True, 4), Q.epass(pool, th, eps, "lean", 4)
        assert np.allclose(S["L"], ref["L"], rtol=1e-9) and np.allclose(S["g"], ref["g"], rtol=1e-7, atol=1e-6)
        assert np.allclose(A["g"], S["g"], rtol=1e-9, atol=1e-9)
        to = dict(th, d=th["d"] + rng.normal(0, 0.01, len(pl))); cur, Lf, acc, _ = Q.block(pool, th, eps, S, to, 2)
        L = Q.epass(pool, cur, eps, False, 4)["L"]
    Q._C.clear()
    assert acc.any() and np.isclose(Lf.sum(), L, rtol=1e-10) and L >= S["L"]


def test_joint_errors_by_hand():
    # two offsets and kappa: two readings of element 0, one of element 1 that also sees kappa, one of kappa alone. The error of
    # offset 1 with kappa free is sqrt(1 + 1/4) for unit noise and a kappa reading of weight 2; held, it is 1
    from scipy.sparse import csr_matrix
    import labs.ch23.joint as J
    M = np.zeros((4, 6 + J.NS)); M[0, 0] = M[1, 0] = 1e3; M[2, 3] = 1e3; M[2, 6] = 1e3; M[3, 6] = 2e3
    free, held = J.errors(csr_matrix(M)), J.errors(csr_matrix(M), ("kap",))
    assert np.allclose(1e3 * free[[0, 3, 6]], [np.sqrt(0.5), np.sqrt(1.25), 0.5], rtol=1e-5)
    assert np.isclose(1e3 * held[3], 1.0, rtol=1e-5) and np.isinf(held[6]) and np.isinf(free[1])
