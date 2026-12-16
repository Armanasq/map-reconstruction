"""Chapter 24 cause test 4: the sub-millimetre b - c miss in diag_eiv.py E1 and E2.

    python -W error -m labs.ch24.diag_refit RUNS_DIR [--smoke]

diag_eiv.py: E3 passed (predicted kappa bias 0.00878, observed 0.00880); E1 (noise 0) missed b - c by 0.21 mm
(se 0.015 mm) and E2 (plane-range regressor, noise 1.5 cm) by 0.49 mm (se 0.09 mm), so the errors-in-variables
hypothesis as written was not supported.
Hypothesis: the remaining miss comes from refitting the planes from the moved returns. A range error that varies
across a patch (kappa rho, the incidence term, and b along beams whose direction varies) leaves the moved returns
slightly off any plane, so the refitted normal and offset no longer match the model.
Tests, written before running (same synthetic as diag_eiv.py):
 F1 noise 0, the planes NOT refitted (the ones the returns were moved onto), regressor rho_plane: the model is then
    exact, so kappa and b - c equal the truth to 1e-9
 F2 noise 0, planes refitted, regressor rho_plane: reproduces the E1 miss of b - c (0.21 mm) within 0.05 mm
 F3 noise 1.5 cm, planes NOT refitted, regressor rho_plane: within 3 se of the truth
Hypothesis supported if F1, F2 and F3 pass.
"""
import json, sys
from pathlib import Path
import numpy as np
import labs.ch16.surfaces as M
import labs.ch20.obs as O20
import labs.ch24.rangeerr as R
from labs.ch24.diag_plane import planes
from labs.ch24.diag_eiv import TRUTH


def est(P, O, pid, npatch, rng, nb, n, c):
    d = P - O; rho = np.linalg.norm(d, axis=1); u = d / rho[:, None]; nu = (n[pid] * u).sum(1)
    y = (n[pid] * (P - c[pid])).sum(1); rp = (n[pid] * (c[pid] - O)).sum(1) / nu
    b, s, *_ = R.fit(y, np.stack([nu * rp, nu], 1), pid, npatch, nb, rng)
    return dict(kappa=float(b[0]), se_kappa=float(s[0]), b_minus_c_m=float(b[1]), se_b_minus_c_m=float(s[1]))


def main(runs, smoke):
    tag = "smoke" if smoke else "full"; out20 = Path(runs) / "ch20/obs" / tag; rng = np.random.default_rng(2404); nb = 50 if smoke else 200
    P, Og, s = R.region_returns(runs, tag)
    pid, n, c, _ = R.patches(P); on = pid >= 0; P, Og, pid = P[on], Og[on], pid[on]
    nu = (n[pid] * (P - Og)).sum(1) / np.linalg.norm(P - Og, axis=1); use = np.abs(nu) >= R.MAXINC
    P, Og = P[use], Og[use]; pid = np.unique(pid[use], return_inverse=True)[1].ravel(); npatch = int(pid.max() + 1)
    n, c, *_ = planes(P, pid, npatch)
    P0 = P - ((n[pid] * (P - c[pid])).sum(1))[:, None] * n[pid]
    r0 = np.linalg.norm(P0 - Og, axis=1); u0 = (P0 - Og) / r0[:, None]; cos = np.abs((n[pid] * u0).sum(1))
    kap, b, cc = TRUTH; t = np.array([kap, b - cc])
    syn = lambda sig: P0 + (kap * r0 + b + cc * (1 / cos - 1) + (rng.normal(0, sig, len(P0)) if sig else 0.0))[:, None] * u0
    P1 = syn(0.0); P2 = syn(0.015)
    f1 = est(P1, Og, pid, npatch, rng, nb, n, c)
    n2, c2, *_ = planes(P1, pid, npatch); f2 = est(P1, Og, pid, npatch, rng, nb, n2, c2)
    f3 = est(P2, Og, pid, npatch, rng, nb, n, c)
    d = lambda q: np.abs(np.array([q["kappa"], q["b_minus_c_m"]]) - t); se = lambda q: np.array([q["se_kappa"], q["se_b_minus_c_m"]])
    out = dict(F1=dict(fit=f1, PASS=bool(np.all(d(f1) <= 1e-9))),
               F2=dict(fit=f2, miss_b_minus_c_m=float(f2["b_minus_c_m"] - t[1]), PASS=bool(abs(abs(f2["b_minus_c_m"] - t[1]) - 0.00021) <= 0.00005)),
               F3=dict(fit=f3, PASS=bool(np.all(d(f3) <= 3 * se(f3)))))
    out["supported"] = bool(out["F1"]["PASS"] and out["F2"]["PASS"] and out["F3"]["PASS"])
    Path(runs, "ch24/rangeerr", tag).mkdir(parents=True, exist_ok=True)
    Path(runs, "ch24/rangeerr", tag, "diag_refit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
