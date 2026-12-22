"""Known-answer tests for Chapter 3. No dataset needed.

    python -m pytest tests            or            python tests/test_ch03.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labs.ch03 import crb, fp32, graph, lm, robust            # noqa: E402


def test_tls_normal_of_an_exact_plane():
    rng = np.random.default_rng(0); uv = rng.uniform(-1, 1, (50, 2))
    n = np.array([1.0, 2.0, 2.0]) / 3; e1 = np.array([2.0, -1.0, 0.0]) / np.sqrt(5); e2 = np.cross(n, e1)
    p = uv[:, :1] * e1 + uv[:, 1:] * e2 + 0.7 * n
    m = crb.tls_normal(p); assert abs(abs(m @ n) - 1) < 1e-12
    m2, d = robust.tls(p); assert abs(abs(m2 @ n) - 1) < 1e-12 and abs(abs(d) - 0.7) < 1e-12


def test_float32_spacing_matches_the_formula():
    # ulp(x) = 2^(floor(log2 x) - 23) for a 24-bit significand
    for x in (1.0, 100.0, 1000.0, 1e5, 6.4e6):
        assert fp32.ulp(x) == 2.0 ** (np.floor(np.log2(x)) - 23)


def test_huber_irls_equals_direct_minimisation():
    q, _ = robust.synthetic(0.1, np.random.default_rng(3), n=300)
    r, _ = robust.compare(q, 0.02)
    assert r["PASS"], r


def test_ransac_draw_count_matches_formula():
    q, _ = robust.synthetic(0.5, np.random.default_rng(5), n=1000)
    n, d, inl, it = robust.ransac(q, rng=np.random.default_rng(6))
    assert it >= int(np.ceil(np.log(1e-3) / np.log(1 - (inl / 1000) ** 3)))


def test_lm_matches_minpack_on_one_cap():
    p = lm.cap(np.random.default_rng(1), 500, 60); x0 = lm.algebraic(p)
    xa, cost = lm.lm(p, x0)
    xb = least_squares(lambda x: lm.res_jac(x, p)[0], x0, jac=lambda x: lm.res_jac(x, p)[1], method="lm").x
    assert np.abs(xa - xb).max() < 1e-7 and all(b <= a for a, b in zip(cost, cost[1:]))


def test_chain_does_not_fill_in():
    n = 40; H = graph.H_of(n, [(k, k + 1) for k in range(n - 1)])
    assert graph.nnz_chol(H, np.arange(n))[0] == 2 * n - 1


def test_one_long_loop_fills_one_column():
    # exercise 7: a chain with an edge from the first pose to the last has 3n - 3 nonzeros in its factor, time order
    for n in (4, 10, 40):
        H = graph.H_of(n, [(k, k + 1) for k in range(n - 1)] + [(0, n - 1)])
        assert graph.nnz_chol(H, np.arange(n))[0] == 3 * n - 3


def test_ransac_does_not_stop_on_a_hopeless_first_draw():
    # 40,000 points without a plane: the first draw explains only its own 3, a share below 1e-4, and the formula for the
    # number of draws then rounded to a negative count and ended the search after one
    p = np.random.default_rng(0).uniform(-50, 50, (40_000, 3))
    assert robust.ransac(p, thr=1e-6, rng=np.random.default_rng(0))[3] == 1000


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
