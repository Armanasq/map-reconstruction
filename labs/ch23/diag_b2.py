"""Cause test for the full run's B2 failure (written before running).

Full run, iteration 0: 59 of 60 parameters agree with central differences (step 1e-6); the offset d of element 2103
does not: analytic -47,942, numeric -32,707,220.

Hypothesis H1: L is not differentiable at that point. Some firing that reaches element 2103 changes discretely when d
moves by 1e-6 (a sub-ray enters or leaves the element's cell, the isolated-pulse shortcut switches, or an echo
appears), so the central difference spans a jump and the analytic value is the derivative of the smooth piece.
Rule: H1 is supported if (a) at least one firing's contribution has a second difference |L(+h) - 2 L(0) + L(-h)| larger
than 1e3 times the median over the firings, (b) that firing shows one of the named switches between -h and +h, and
(c) without the jumping firings, the central difference agrees with the analytic gradient restricted to the same
firings to the B2 tolerance (1e-4 relative). If (a) fails, or (c) fails, H1 is refuted and the analytic gradient is
suspect.
Run: CH23_ENGINE=fast WORKERS=20 python -m labs.ch23.diag_b2 OUT.json [ELEMENT SEED [--smoke] [FIT.npz]]
     (default: element 2103, seed 2300, the full scene, the usual start)

22 Dec 2026, two more B2 failures, same rule, written before running: element 1832 of the smoke scene with seed 2301 at the
usual start (analytic -574.29, numeric -567.40), and element 2100 of the smoke scene with seed 2300 at the smoke-13 fit
(analytic 982.2, numeric -9,686,143; there the search had moved some elements before B2 was taken, so the state differs a little).
History (22 Dec): both numbers reproduce (-567.40; -9,686,146). In each case one firing makes the whole difference (1 of 20: a kink, one-sided
derivatives -8.1 and -21.9; 1 of 151: a jump of 19.4), and without it the two gradients agree to 1e-9 and 5e-7. No sub-ray changes its cell there,
so rule (b) is not met and H1 as written fails: the switch is another one, not identified. B2 stays failed in both runs.
"""
import json, sys
from pathlib import Path
import numpy as np
from labs.ch23 import batch as B

J, h = 2103, 1e-6


def per_firing(idx, th, eps):
    cr = B.crossings(B.G["o"][idx], B.G["u"][idx], th["d"]); L = np.zeros(len(idx)); masks = []
    for i, (f, c) in enumerate(zip(idx, cr)):
        masks.append({x[0]: x[1].copy() for x in c} if len(c) <= B.MMAX else "skipped")
        if len(c) > B.MMAX:
            continue
        js = np.array([x[0] for x in c], np.int64); zs, logp, _ = B.firing(c, B.G["obs"][f], th, False)
        q = np.prod(np.where(zs, eps[js], 1 - eps[js]), axis=1) if len(js) else np.ones(1); ok = q > 0
        L[i] = float((q[ok] * logp[ok]).sum())
    return L, masks


def main(out, J=J, seed=2300, smoke=False, fit=None):
    rng = np.random.default_rng(seed); P, off, tr, pl = B.scene(rng); o, u = B.firings(smoke); B._init(P, off, pl, o, u, None)
    th_true = dict(d=tr["d"], lb=tr["lb"], lt=tr["lt"], **B.TRUTH); obs = B.simulate(o, u, th_true, tr["z"], rng); B._init(P, off, pl, o, u, obs)
    nE = len(tr["d"]); th = dict(d=np.zeros(nE), lb=np.full(nE, np.log(0.2)), lt=np.zeros(nE), **B.INIT); eps = np.full(nE, 0.9)
    th["lt"] = B.data_start(o, u, obs, nE)[1]
    if fit:
        z = np.load(fit); eps = z["eps"]; th = {k: (z[k].copy() if z[k].ndim else float(z[k])) for k in z.files if k != "eps"}
    cr = B.crossings(o, u, th["d"]); idx = np.array([f for f, c in enumerate(cr) if len(c) <= B.MMAX and any(x[0] == J for x in c)])
    res = {}
    for s in (-1, 0, 1):
        t2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in th.items()}; t2["d"][J] += s * h; res[s] = per_firing(idx, t2, eps)
    Lm, L0, Lp = res[-1][0], res[0][0], res[1][0]; sec = np.abs(Lp - 2 * L0 + Lm); med = float(np.median(sec)) or 1e-300
    jump = np.nonzero(sec > 1e3 * med)[0]
    rows = []
    for i in jump:
        f = int(idx[i]); mm, mp = res[-1][1][i], res[1][1][i]
        sw = "elements differ" if (mm == "skipped") != (mp == "skipped") or set(mm) != set(mp) else \
             ("sub-ray mask differs" if any(not np.array_equal(mm[k], mp[k]) for k in mm) else "no mask change")
        rows.append(dict(firing=f, event=[float(x) for x in B.G["obs"][f]], L_minus=float(Lm[i]), L0=float(L0[i]), L_plus=float(Lp[i]),
                         one_sided_minus=float((L0[i] - Lm[i]) / h), one_sided_plus=float((Lp[i] - L0[i]) / h), switch=sw))
    keep = np.setdiff1d(np.arange(len(idx)), jump); num_keep = float((Lp[keep] - Lm[keep]).sum() / (2 * h))
    cr0 = B.crossings(B.G["o"][idx[keep]], B.G["u"][idx[keep]], th["d"]); S = 0.0   # analytic, reference engine
    for f, c in zip(idx[keep], cr0):
        js = np.array([x[0] for x in c], np.int64); zs, logp, per = B.firing(c, B.G["obs"][f], th, True)
        q = np.prod(np.where(zs, eps[js], 1 - eps[js]), axis=1)
        S += sum(float(qz) * pz[0].get(("d", J), 0.0) for qz, pz in zip(q, per) if pz is not None and qz > 0)
    r_ok = abs(S - num_keep) <= max(1e-4 * abs(num_keep), 1e-6)
    r = dict(element=J, firings=len(idx), median_second_diff=med, jumping=rows, numeric_all=float((Lp - Lm).sum() / (2 * h)),
             numeric_without_jumps=num_keep, analytic_without_jumps=S,
             H1=bool(len(rows) > 0 and all(x["switch"] != "no mask change" for x in rows) and r_ok))
    Path(out).write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1)[:3000])


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--smoke"]
    main(a[0], *(int(x) for x in a[1:3]), smoke="--smoke" in sys.argv, fit=a[3] if len(a) > 3 else None)
