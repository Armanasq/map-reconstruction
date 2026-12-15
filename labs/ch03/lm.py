"""Chapter 3: Gauss-Newton and Levenberg-Marquardt on a geometric sphere fit, and the bias of the algebraic fit.

    python -m labs.ch03.lm OUT_DIR [--smoke]

Problem: points on a cap of a sphere (R = 1 m, centre 0) within a half-angle alpha of its pole, as a sensor sees one
side of a curved object, with isotropic Gaussian noise sigma = 2 cm. Unknowns x = (c, R). Residuals
r_i = |p_i - c| - R (geometric fit). The algebraic fit of Chapter 2 solves |p|^2 = 2 p.c + k linearly.

  lm()  a 25-line Levenberg-Marquardt written here: damping lambda (J^T J + lambda diag(J^T J)) dx = -J^T r, lambda / 3
        after a step that lowers the cost, x 2 after one that does not
  gn()  the same without damping (lambda = 0), steps always taken

Criteria, written before running:
 L1 lm() and MINPACK (scipy.optimize.least_squares, method 'lm', an independent implementation) reach the same
    solution from the algebraic start: centre and radius within 1e-9 m, on every one of M trials (alpha = 60 deg).
 L2 the algebraic fit on a 30-degree cap is biased low: its mean radius error is negative and larger in magnitude than
    5 Monte Carlo standard errors and than the geometric fit's mean error.
 Reported, not a criterion: from a start 0.8 m beyond the surface on the wrong side (alpha = 30 deg), the cost per
 iteration of gn() and lm(). The first version started exactly on the cap's axis, where gn() met a singular normal
 matrix in its first steps; the start is now 0.22 m off the axis, and a singular step ends gn() with a NaN cost.
SMOKE (--smoke): M = 50.
History: the full run failed L1 (3.9e-9 m). Cause tests on the worst trial: the problem is well conditioned (cond(J) =
11). lm() ends at the floor where the cost, a sum of 500 squares, no longer resolves the decrease still available
(rounding of the sum about 3e-16, remaining decrease about 1.5e-16): every later step is rejected and the cost repeats
to the last digit, with the gradient at 3.5e-8. MINPACK, with its own acceptance test, reaches 7e-10, but restarted 20
times from starts 1e-6 apart it scatters by 1.7e-9 m itself. The 1e-9 limit was set below what either termination
reaches. A gradient-or-step stopping test was added to lm(); it changes nothing here, because the steps are rejected
first. L1 is kept as written and reported as failed.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from recon3d.runrec import RunRecord


def res_jac(x, p):
    d = p - x[:3]; nrm = np.linalg.norm(d, axis=1)
    return nrm - x[3], np.c_[-d / nrm[:, None], -np.ones(len(p))]


def lm(p, x, lam=1e-3, damp=True, iters=100):
    r, J = res_jac(x, p); cost = [0.5 * r @ r]
    for _ in range(iters):
        A = J.T @ J; g = J.T @ r
        try:
            dx = np.linalg.solve(A + (lam * np.diag(np.diag(A)) if damp else 0), -g)
        except np.linalg.LinAlgError:                                   # undamped normal equations can be singular
            cost.append(float("nan")); break
        r1, J1 = res_jac(x + dx, p); c1 = 0.5 * r1 @ r1
        if c1 < cost[-1] or not damp:
            x, r, J = x + dx, r1, J1; lam /= 3; cost.append(c1)
            # stop on the gradient or the step; at the cost floor (History) steps are rejected before this is reached
            if np.abs(J.T @ r).max() < 1e-13 or np.abs(dx).max() < 1e-15 * (np.abs(x).max() + 1e-15): break
        else:
            lam *= 2; cost.append(cost[-1])
    return x, cost


def algebraic(p):
    A = np.c_[2 * p, np.ones(len(p))]; s = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0]
    return np.r_[s[:3], np.sqrt(s[3] + s[:3] @ s[:3])]


def cap(rng, n, alpha_deg, sigma=0.02):
    ct = rng.uniform(np.cos(np.radians(alpha_deg)), 1, n); st = np.sqrt(1 - ct ** 2); ph = rng.uniform(0, 2 * np.pi, n)
    return np.c_[st * np.cos(ph), st * np.sin(ph), ct] + rng.normal(0, sigma, (n, 3))


def main(out, smoke):
    M = 50 if smoke else 1000; cfg = dict(M=M, n=500, R=1.0, sigma=0.02, alpha_L1=60, alpha_L2=30, smoke=smoke)
    out = Path(out) / ("smoke" if smoke else "full"); rng = np.random.default_rng(3)
    with RunRecord(out, cfg) as rec:
        d1 = []
        for _ in range(M):
            p = cap(rng, 500, 60); x0 = algebraic(p)
            xa, _ = lm(p, x0); xb = least_squares(lambda x: res_jac(x, p)[0], x0, jac=lambda x: res_jac(x, p)[1], method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15).x
            d1.append(np.abs(xa - xb).max())
        L1 = dict(max_diff_m=float(max(d1)), PASS=bool(max(d1) < 1e-9))
        ea, eg = [], []
        for _ in range(M):
            p = cap(rng, 500, 30); x0 = algebraic(p); xg, _ = lm(p, x0); ea.append(x0[3] - 1); eg.append(xg[3] - 1)
        ea, eg = np.array(ea), np.array(eg)
        L2 = dict(alg_bias_m=float(ea.mean()), alg_se_m=float(ea.std() / np.sqrt(M)), geo_bias_m=float(eg.mean()), geo_se_m=float(eg.std() / np.sqrt(M)),
                  alg_sd_m=float(ea.std()), geo_sd_m=float(eg.std()))
        L2["PASS"] = bool(L2["alg_bias_m"] < 0 and abs(L2["alg_bias_m"]) > 5 * L2["alg_se_m"] and abs(L2["alg_bias_m"]) > abs(L2["geo_bias_m"]))
        p = cap(np.random.default_rng(11), 500, 30); x0 = np.r_[0.2, 0.1, 1.8, 1.0]       # centre 0.8 m beyond the surface, off the axis
        xg, cg = lm(p, x0, damp=False, iters=30); xl, cl = lm(p, x0, iters=60)
        trace = dict(start=x0.tolist(), gn=dict(cost=cg, end=xg.tolist()), lm=dict(cost=cl, end=xl.tolist()))
        res = dict(cfg, L1=L1, L2=L2, trace=trace, PASS=bool(L1["PASS"] and L2["PASS"])); rec.extra["PASS"] = res["PASS"]
        (out / "lm.json").write_text(json.dumps(res, indent=1))
    print("PASS", res["PASS"], "L1", L1, "\nL2", L2)
    print("GN cost", [f"{c:.3g}" for c in cg[:12]], "end", np.round(xg, 4)); print("LM cost", [f"{c:.3g}" for c in cl[:16]], "end", np.round(xl, 4), len(cl))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
