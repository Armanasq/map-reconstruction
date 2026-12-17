"""Cause test for the glass offsets of Chapter 23 (generator 1, smoke).

    python -W error -m labs.ch23.diag_glass FIT_NPZ OUT_JSON

Observation: from every start, the 28 well-observed glass elements end 44-50 mm from their true offsets (23 mm even
from the true elements), while every other material ends within 0.7-3.1 mm.
Hypothesis: the foreground term drags the glass. Its 8 positions sit at fixed fractions of the range to a firing's
first element, which through the window is the glass, so a glass offset moves the foreground positions of every
firing through it.
Rule, written before running: at the fitted state, shift every glass offset by delta from its true value (delta = -6
to +6 cm, 1 cm steps) and record the bound, once with the fitted pf and once with pf = 1e-9. Supported if the
fitted-pf profile peaks more than 3 cm from 0 and the pf = 1e-9 profile within 1 cm of 0; refuted otherwise.
"""
import json, sys
import numpy as np
from labs.ch23 import batch as B
from labs.ch23 import fast as F


def main(fit, out):
    rng = np.random.default_rng(2300)
    P, off, tr, pl = B.scene(rng); o, u = B.firings(True); B._init(P, off, pl, o, u, None)
    tht = dict(d=tr["d"], lb=tr["lb"], lt=tr["lt"], **B.TRUTH); obs = B.simulate(o, u, tht, tr["z"], rng); B._init(P, off, pl, o, u, obs)
    z = np.load(fit); eps = z["eps"]; th = {k: (z[k].copy() if z[k].ndim else float(z[k])) for k in ("d", "lb", "lt", "kap", "off", "cinc", "sig", "pf", "pc")}
    g = pl == [p["name"] for p in P].index("glass")
    res = dict(fitted_glass_minus_truth_mm=1e3 * float(np.median((th["d"] - tr["d"])[g & tr["z"]])))
    for name, pf in (("fitted_pf", th["pf"]), ("pf_zero", 1e-9)):
        rows = []
        for dl in np.arange(-0.06, 0.0601, 0.01):
            t2 = dict(th, pf=pf, d=th["d"].copy()); t2["d"][g] = tr["d"][g] + dl
            rows.append((round(float(dl), 3), float(F.chunk(0, len(obs), t2, eps, False)["L"])))
        best = max(rows, key=lambda x: x[1])[0]
        res[name] = dict(profile=rows, argmax_m=best)
        print(name, "argmax", best, [round(v - rows[6][1], 2) for _, v in rows], flush=True)
    res["supported"] = bool(abs(res["fitted_pf"]["argmax_m"]) > 0.03 and abs(res["pf_zero"]["argmax_m"]) <= 0.01)
    print("supported", res["supported"], "fitted glass - truth (mm)", res["fitted_glass_minus_truth_mm"])
    with open(out, "w") as fh:
        fh.write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
