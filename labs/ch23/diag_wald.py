"""Chapter 23, cause test: why do too many backscatters miss by more than 3 joint standard errors, even from the true start?

    python -W error -m labs.ch23.diag_wald OUT_JSON SEED FIT.npz JOINT.npz      (JOINT.npz: written by joint.py for that seed)

B3J counts 20 to 21 determined backscatters outside 3 standard errors where at most 5 are allowed, in the fits that start
at the truth. Hypothesis H_wald, rule written before the run: the likelihood is not a parabola there, so an error taken from
its curvature at the truth is no measure of it. For each missed backscatter the fit is taken as it is and this one
number is set to its true value. A true value that the data exclude costs more than 4.5 (half of 3 squared). Supported if at
least three quarters of the missed ones cost 4.5 or less, refuted if fewer than half do. The other parameters are held, so
the cost is an upper limit of what it would be after a new fit. Control: the backscatters within 3 standard errors, of which
nine in ten should cost 4.5 or less.
"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from labs.ch23 import quick as Q
from labs.ch23.joint import LIMIT


def main(out, seed, fit, joint):
    P, tr, pl, th0, _ = Q.small_scene(int(seed)); y = np.load(fit); eps = y["eps"]; th = {k: (y[k] if y[k].ndim else float(y[k])) for k in y.files if k != "eps"}; J = np.load(joint)
    se = J["apparent"][1:3 * len(pl):3]; use = np.nonzero((J["reach"] >= 20) & J["z"] & (se < LIMIT["lb"]))[0]; e = (th["lb"][use] - th0["lb"][use]) / se[use]
    miss = use[np.abs(e) > 3]; rest = use[np.abs(e) <= 3]; ctrl = np.random.default_rng(0).choice(rest, 40, replace=False); cost = {}
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "2"))) as pool:
        L0 = Q.epass(pool, th, eps, False, 32)["L"]
        for j in (*miss, *ctrl):
            lb = th["lb"].copy(); lb[j] = th0["lb"][j]; cost[int(j)] = float(L0 - Q.epass(pool, dict(th, lb=lb), eps, False, 32)["L"])
    a, b = (float(np.mean([cost[int(j)] <= 4.5 for j in k])) for k in (miss, ctrl)); z = dict(zip(use, e))
    res = dict(seed=int(seed), missed=len(miss), cost_4_5_or_less=a, control=b, existence_lost=int((eps[miss] < 0.5).sum()), H_wald="supported" if a >= 0.75 else "refuted" if a < 0.5 else "undecided", control_ok=b >= 0.9,
               rows=[dict(element=int(j), material=P[pl[j]]["name"], true=float(np.exp(th0["lb"][j])), fitted=float(np.exp(th["lb"][j])), se=float(se[j]), in_se=float(z[j]), existence=float(eps[j]), cost=cost[int(j)]) for j in miss])
    Path(out).write_text(json.dumps(res, indent=1)); print({k: v for k, v in res.items() if k != "rows"})
    for r in res["rows"]:
        print(f"{r['element']:5d} {r['material']:12s} {r['true']:.4f} {r['fitted']:.4f} se {r['se']:.2f} {r['in_se']:+6.1f} se, existence {r['existence']:.2f}, cost {r['cost']:.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
