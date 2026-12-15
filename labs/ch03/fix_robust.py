"""Chapter 3, the R2 failure revisited: a redescending loss on the same synthetic set.

    python -m labs.ch03.fix_robust OUT_DIR

R2 failed because Huber caps the influence of an outlier but never sets it to zero, and a hundred capped pulls on one
side move the plane by (m / n_in) k s / (2 Phi(k) - 1) (labs/ch03/robust.py, History). A redescending loss gives zero
influence beyond a cut-off. Tukey's biweight is one of the losses the SLAM Handbook lists for this purpose (Carlone et
al., 2026, Sec. 3.3 and Fig. 3.5), with weight w = (1 - (r / c s)^2)^2 for |r| < c s and 0 beyond. It is not convex, so
IRLS needs a start near the answer (same section). The start here is the Huber plane, whose error is 3.4 mm.

Data: the R2 set itself (seed 7, first draw: 1,000 points, 2 cm noise on z = 0, 10 % one-sided outliers 0.1-1 m).
c = 4.685, the value that keeps 95 % of the least-squares efficiency under Gaussian noise, as k = 1.345 does for Huber.
c s = 9.4 cm, below the nearest outlier (10 cm).

Criteria, written before running:
 R2b |biweight offset| < 3 bound SD (the bound of R2, sigma / sqrt(n_in) = 0.67 mm)
 R2o (a known answer independent of the loss) the biweight plane agrees with total least squares on the 900 points
     known to be inliers within one bound SD in offset
R2 itself stays failed: it is a statement about Huber.
Writes fix_robust.json.
"""
import json, sys
from pathlib import Path
import numpy as np
from labs.ch03.robust import K, irls, synthetic, tls
from recon3d.runrec import RunRecord

C_BW = 4.685


def biweight(p, s, n0):
    n, d = n0; it = 0
    for it in range(1, 500):
        r = p @ n - d; a = r / (C_BW * s); w = np.where(np.abs(a) < 1, (1 - a ** 2) ** 2, 0.0)
        n1, d1 = tls(p, w); n1 *= np.sign(n1 @ n)
        done = np.linalg.norm(n1 - n) < 1e-13 and abs(d1 - d) < 1e-13; n, d = n1, d1
        if done: break
    return n, d, it, int((w == 0).sum())


def main(out):
    out = Path(out)
    with RunRecord(out, dict(seed=7, c=C_BW, k=K, start="huber IRLS")) as rec:
        rng = np.random.default_rng(7); q, nin = synthetic(0.1, rng); sd = 0.02 / np.sqrt(nin); m = len(q) - nin
        nh, dh, _ = irls(q, 0.02); off_h = dh * np.sign(nh[2])
        nb, db, it, zero = biweight(q, 0.02, (nh, dh)); off_b = db * np.sign(nb[2])
        no, do = tls(q[m:]); off_o = do * np.sign(no[2])
        res = dict(bound_sd_m=sd, huber_offset_m=off_h, biweight_offset_m=off_b, inlier_tls_offset_m=off_o,
                   biweight_iterations=it, zero_weight_points=zero, outliers=m)
        res["R2b"] = bool(abs(off_b) < 3 * sd); res["R2o"] = bool(abs(off_b - off_o) < sd)
        res["PASS"] = res["R2b"] and res["R2o"]; rec.extra["PASS"] = res["PASS"]
        (out / "fix_robust.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
