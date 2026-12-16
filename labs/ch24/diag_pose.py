"""Chapter 24 cause test: does pose error between visits make the scale estimate kappa implausible?

    python -W error -m labs.ch24.diag_pose RUNS_DIR [--smoke]

The smoke fit of rangeerr.py gave kappa = 0.016 (se 0.0037) and b - c = 6.1 cm, against at most 3 cm of range bias
measured directly against the survey in Chapter 6. Hypothesis: the reference trajectory is off by a few centimetres
between the visits to a patch, and because the visits see the patch from different ranges, the fit puts that offset
on kappa.
Test: refit with one free offset per patch and visit instead of one per patch. A visit is a run of sweeps seeing the
patch with no gap above 20 sweeps (2 s). Pose error that is constant over a visit is then absorbed; kappa and b - c
are estimated only from the range spread within each visit. Control: the same refit with one offset per patch and
per random half of its returns (assigned at random, not by time), which absorbs nothing systematic.
Decision, written before running:
 hypothesis supported if, with visit offsets, |kappa| < 0.002 or kappa is within 2 se of 0, AND the control kappa stays
 within 2 se of the per-patch kappa (0.016 in the smoke run). Otherwise not supported.
"""
import json, sys
from pathlib import Path
import numpy as np
import labs.ch16.surfaces as M
import labs.ch20.obs as O20
import labs.ch24.rangeerr as R

GAP = 20


def groups(pid, sw):
    """Patch-visit index: sort by (patch, sweep), start a new visit when the patch changes or the sweep gap exceeds GAP."""
    o = np.lexsort((sw, pid)); p, s = pid[o], sw[o]
    new = np.r_[True, (p[1:] != p[:-1]) | (s[1:] - s[:-1] > GAP)]
    g = np.empty(len(pid), np.int64); g[o] = np.cumsum(new) - 1
    return g


def main(runs, smoke):
    tag = "smoke" if smoke else "full"; out20 = Path(runs) / "ch20/obs" / tag; rng = np.random.default_rng(2401)
    P, Og, s = R.region_returns(runs, tag)
    pid, n, c, _ = R.patches(P); on = pid >= 0
    y, X, rho, nu = R.design(P[on], Og[on], pid[on], n, c); use = np.abs(nu) >= R.MAXINC
    pp, sw, y = pid[on][use], s[on][use], y[use]; X2 = np.stack([nu[use] * rho[use], nu[use]], 1)   # the measured-range regressor this test was written for
    out = {}
    for name, grp in (("patch", pp), ("patch_visit", groups(pp, sw)), ("control_random_half", pp * 2 + rng.integers(0, 2, len(pp)))):
        grp = np.unique(grp, return_inverse=True)[1].ravel(); ng = int(grp.max() + 1)
        beta, se, sig, cond, _ = R.fit(y, X2, grp, ng, 50, rng)
        out[name] = dict(groups=ng, kappa=float(beta[0]), se_kappa=float(se[0]), b_minus_c_m=float(beta[1]), se_b_minus_c_m=float(se[1]), sigma_m=sig)
    v, p0, cr = out["patch_visit"], out["patch"], out["control_random_half"]
    out["supported"] = bool((abs(v["kappa"]) < 0.002 or abs(v["kappa"]) < 2 * v["se_kappa"]) and abs(cr["kappa"] - p0["kappa"]) < 2 * p0["se_kappa"])
    Path(runs, "ch24/rangeerr", tag).mkdir(parents=True, exist_ok=True)
    Path(runs, "ch24/rangeerr", tag, "diag_pose.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
