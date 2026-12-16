"""Chapter 24 cause test 5: why diag_refit.py F1 is exact on the smoke region but not on the full region.

    python -W error -m labs.ch24.diag_sides RUNS_DIR [--smoke]

diag_refit.py F1 (noise 0, planes not refitted, plane-range regressor) recovered the truth to 1e-17 on the smoke region
and missed it by about 1e-6 on the full region, against a criterion of 1e-9. The derivation behind F1 needs
sign(n . u) to be the same for every return of a patch, so that the patch offset absorbs c sign(n . u).
Hypothesis: some full-region patches are seen from both sides (thin objects such as boards, gates and railings), so the
sign varies within the patch and the incidence term leaks into the fit.
Tests, written before running (synthetic as diag_refit.py F1):
 G1 the number of patches with returns of both signs of n . u is above 0 on the full region and 0 on the smoke region
 G2 F1 with one offset per patch and side (sign of n . u) instead of per patch: truth to 1e-9
Hypothesis supported if G1 and G2 pass. Reported in every case: the fit on the real returns with offsets per patch and
side, and the share of returns on two-sided patches.
"""
import json, sys
from pathlib import Path
import numpy as np
import labs.ch24.rangeerr as R
from labs.ch24.diag_plane import planes
from labs.ch24.diag_eiv import TRUTH


def fit2(P, O, grp, ng, n_ret, c_ret, rng, nb):
    d = P - O; rho = np.linalg.norm(d, axis=1); u = d / rho[:, None]; nu = (n_ret * u).sum(1)
    y = (n_ret * (P - c_ret)).sum(1); rp = (n_ret * (c_ret - O)).sum(1) / nu
    b, s, *_ = R.fit(y, np.stack([nu * rp, nu], 1), grp, ng, nb, rng)
    return dict(kappa=float(b[0]), se_kappa=float(s[0]), b_minus_c_m=float(b[1]), se_b_minus_c_m=float(s[1]))


def main(runs, smoke):
    tag = "smoke" if smoke else "full"; rng = np.random.default_rng(2405); nb = 50 if smoke else 200
    P, Og, s = R.region_returns(runs, tag)
    pid, n, c, _ = R.patches(P); on = pid >= 0; P, Og, pid = P[on], Og[on], pid[on]
    nu = (n[pid] * (P - Og)).sum(1) / np.linalg.norm(P - Og, axis=1); use = np.abs(nu) >= R.MAXINC
    P, Og = P[use], Og[use]; pid = np.unique(pid[use], return_inverse=True)[1].ravel(); npatch = int(pid.max() + 1)
    n, c, *_ = planes(P, pid, npatch)
    side = ((n[pid] * (P - Og)).sum(1) > 0).astype(np.int64)
    two = np.bincount(pid, side, npatch); cnt = np.bincount(pid, minlength=npatch); twosided = (two > 0) & (two < cnt)
    P0 = P - ((n[pid] * (P - c[pid])).sum(1))[:, None] * n[pid]
    r0 = np.linalg.norm(P0 - Og, axis=1); u0 = (P0 - Og) / r0[:, None]; cos = np.abs((n[pid] * u0).sum(1))
    kap, b, cc = TRUTH; t = np.array([kap, b - cc]); P1 = P0 + (kap * r0 + b + cc * (1 / cos - 1))[:, None] * u0
    ps = np.unique(pid * 2 + side, return_inverse=True)[1].ravel(); nps = int(ps.max() + 1)
    g_patch = fit2(P1, Og, pid, npatch, n[pid], c[pid], rng, nb)
    g_side = fit2(P1, Og, ps, nps, n[pid], c[pid], rng, nb)
    dev = lambda q: float(np.max(np.abs(np.array([q["kappa"], q["b_minus_c_m"]]) - t)))
    out = dict(patches=npatch, two_sided_patches=int(twosided.sum()), returns=int(len(P)),
               returns_on_two_sided=int(cnt[twosided].sum()),
               G1=dict(PASS=bool(twosided.sum() > 0) if not smoke else bool(twosided.sum() == 0)),
               F1_per_patch=dict(fit=g_patch, max_deviation=dev(g_patch)),
               G2=dict(fit=g_side, max_deviation=dev(g_side), PASS=bool(dev(g_side) <= 1e-9)),
               real_per_patch_and_side=fit2(P, Og, ps, nps, n[pid], c[pid], rng, nb))
    out["supported"] = bool(out["G1"]["PASS"] and out["G2"]["PASS"])
    Path(runs, "ch24/rangeerr", tag).mkdir(parents=True, exist_ok=True)
    Path(runs, "ch24/rangeerr", tag, "diag_sides.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
