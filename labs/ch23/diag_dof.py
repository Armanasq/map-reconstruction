"""Chapter 23, cause test for B4's sigma: is the noise estimate small because the offsets already used up part of the data?

    WORKERS=n python -W error -m labs.ch23.diag_dof FIT.npz OUT_JSON

The M-step sets sigma^2 = RSS / sw, with sw the weight of all echoes. Every element with echoes also had its own offset
fitted to them, and a fitted offset takes up one residual. The unbiased divisor is sw - p, with p the number of offsets
(and the three range-error terms) that echoes determine: an element whose echoes weigh w in all spends min(1, w). The
weight is read from the information on the offset, w = B_dd sigma^2 (exact for beams along the normal, less at a slant).

H_dof, written before running (truth-start smoke fit; sigma 14.646 mm against 15, 6.2 standard errors low; 33,019 echoes):
 supported if p lies in 1,542 +- 502 (two standard errors around the number that would explain the miss exactly) and the
 corrected sigma is within 3 standard errors of 15 mm; refuted if p is below 500.
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import labs.ch23.batch as M


def main(fit, out):
    rng = np.random.default_rng(2300); P, off, tr, pl = M.scene(rng); o, u = M.firings(True); M._init(P, off, pl, o, u, None)
    obs = M.simulate(o, u, dict(d=tr["d"], lb=tr["lb"], lt=tr["lt"], **M.TRUTH), tr["z"], rng); W = int(os.environ.get("WORKERS", "4"))
    M._init(P, off, pl, o, u, obs); z = np.load(fit); eps = z["eps"]; th = {k: (z[k] if z[k].ndim else float(z[k])) for k in z.files if k != "eps"}
    with ProcessPoolExecutor(W, initializer=M._init, initargs=(P, off, pl, o, u, obs)) as pool:
        S = M.epass(pool, th, eps, True, 8 * W)
    w = S["B"][:, 0, 0] * th["sig"] ** 2; p = float(np.minimum(w, 1).sum()) + 3; sw = float(S["sw"])
    sig = th["sig"] * np.sqrt(sw / (sw - p)); se = sig / np.sqrt(2 * (sw - p))
    r = dict(bound=float(S["L"] + M.prior_entropy(eps)), echoes=sw, elements_with_echoes=int((w > 0.5).sum()), p=p, sigma_ml=th["sig"], sigma_corrected=float(sig), se=float(se),
             miss_ml_se=float((th["sig"] - 0.015) / (th["sig"] / np.sqrt(2 * sw))), miss_corrected_se=float((sig - 0.015) / se))
    r["H_dof"] = "supported" if abs(p - 1542) <= 502 and abs(r["miss_corrected_se"]) <= 3 else "refuted" if p < 500 else "undecided"
    Path(out).write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
