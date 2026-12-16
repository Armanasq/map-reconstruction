"""Chapter 24 cause test 3: errors in variables.

    python -W error -m labs.ch24.diag_eiv RUNS_DIR [--smoke]

diag_plane.py T1 found that the pipeline itself is biased: synthetic truth kappa = -0.002 came back as +0.0070
(se 0.0019) with plane offsets only and +0.0071 (se 0.0019) with offsets and tilts. Tilts were not the cause (they hold
2 % of the design variance).
Hypothesis: the regressor rho is the measured range, which contains the same range noise e that enters the response
y = n . (p - c) through (n . u) e. The regressor is then correlated with the error, and least squares is biased. With
offsets only, the bias of (kappa, b - c) is approximately (Xc' Xc)^-1 [sum_i nu_i^2 sigma^2 (1 - 1/m_s), 0]', where
m_s is the number of returns of the patch.
Tests, written before running (synthetic as diag_plane.py: returns moved onto their fitted planes, range error added
along each beam, planes refitted; truth kappa -0.002, b 2 cm, c 1 cm):
 E1 noise 0: the offsets-only fit lies within 3 se of the truth, or within 1e-4 when the se is below 1e-5
 E2 noise 1.5 cm, regressor = range to the fitted plane along the beam, rho_plane = n . (c - o) / (n . u), which holds
    the patch's averaged noise only: within 3 se of the truth
 E3 hand calculation: the predicted kappa bias with the measured regressor at 1.5 cm noise is within 30 % of the
    observed bias (observed minus truth)
Hypothesis supported if E1, E2 and E3 pass. The real-data fit with rho_plane is reported in every case.
"""
import json, sys
from pathlib import Path
import numpy as np
import labs.ch16.surfaces as M
import labs.ch20.obs as O20
import labs.ch24.rangeerr as R
from labs.ch24.diag_plane import planes

TRUTH = (-0.002, 0.02, 0.01)


def est(P, O, pid, npatch, rng, nb, reg, sigma=None):
    n, c, *_ = planes(P, pid, npatch); d = P - O; rho = np.linalg.norm(d, axis=1); u = d / rho[:, None]
    nu = (n[pid] * u).sum(1); y = (n[pid] * (P - c[pid])).sum(1)
    rp = (n[pid] * (c[pid] - O)).sum(1) / nu
    X = np.stack([nu * (rho if reg == "measured" else rp), nu], 1)
    b, s, *_ = R.fit(y, X, pid, npatch, nb, rng); out = dict(kappa=float(b[0]), se_kappa=float(s[0]), b_minus_c_m=float(b[1]), se_b_minus_c_m=float(s[1]))
    if sigma:
        m = np.bincount(pid, minlength=npatch)[pid]; Xc = R.center(X, pid, npatch)
        out["predicted_bias"] = (np.linalg.solve(Xc.T @ Xc, np.array([np.sum(nu ** 2 * sigma ** 2 * (1 - 1 / m)), 0.0]))).tolist()
    return out


def main(runs, smoke):
    tag = "smoke" if smoke else "full"; out20 = Path(runs) / "ch20/obs" / tag; rng = np.random.default_rng(2403); nb = 50 if smoke else 200
    P, Og, s = R.region_returns(runs, tag)
    pid, n, c, _ = R.patches(P); on = pid >= 0; P, Og, pid = P[on], Og[on], pid[on]
    nu = (n[pid] * (P - Og)).sum(1) / np.linalg.norm(P - Og, axis=1); use = np.abs(nu) >= R.MAXINC
    P, Og = P[use], Og[use]; pid = np.unique(pid[use], return_inverse=True)[1].ravel(); npatch = int(pid.max() + 1)
    n, c, *_ = planes(P, pid, npatch)
    P0 = P - ((n[pid] * (P - c[pid])).sum(1))[:, None] * n[pid]
    r0 = np.linalg.norm(P0 - Og, axis=1); u0 = (P0 - Og) / r0[:, None]; cos = np.abs((n[pid] * u0).sum(1))
    kap, b, cc = TRUTH; t = np.array([kap, b - cc])

    def syn(sig):
        e = kap * r0 + b + cc * (1 / cos - 1) + (rng.normal(0, sig, len(P0)) if sig else 0.0); return P0 + e[:, None] * u0

    def within(q):
        d = np.abs(np.array([q["kappa"], q["b_minus_c_m"]]) - t); se = np.array([q["se_kappa"], q["se_b_minus_c_m"]])
        return bool(np.all((d <= 3 * se) | ((se < 1e-5) & (d < 1e-4))))

    e1 = est(syn(0.0), Og, pid, npatch, rng, nb, "measured"); P15 = syn(0.015)
    e2 = est(P15, Og, pid, npatch, rng, nb, "plane"); e3 = est(P15, Og, pid, npatch, rng, nb, "measured", sigma=0.015)
    obs_bias = e3["kappa"] - kap; pred = e3["predicted_bias"][0]
    out = dict(E1=dict(fit=e1, PASS=within(e1)), E2=dict(fit=e2, PASS=within(e2)),
               E3=dict(fit=e3, observed_bias=obs_bias, predicted_bias=pred, PASS=bool(abs(pred - obs_bias) <= 0.3 * abs(obs_bias))),
               real=dict(measured=est(P, Og, pid, npatch, rng, nb, "measured"), plane=est(P, Og, pid, npatch, rng, nb, "plane")))
    out["supported"] = bool(out["E1"]["PASS"] and out["E2"]["PASS"] and out["E3"]["PASS"])
    Path(runs, "ch24/rangeerr", tag).mkdir(parents=True, exist_ok=True)
    Path(runs, "ch24/rangeerr", tag, "diag_eiv.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
