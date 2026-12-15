"""Chapter 4: pose uncertainty pushed to a point, first order against Monte Carlo.

    python -m labs.ch04.cov OUT_DIR

A pose T (rotated 30 degrees about a tilted axis, translated) sees a point 20 m ahead of the sensor, p = (20, 0, 0).
The pose is perturbed on the right, T exp(xi), with xi ~ N(0, diag(st^2 I, sr^2 I)), st = 1 cm and sr = 1, 10 and 30
degrees. M = 200,000 samples per case.

Checks, written before running:
 P1 at sr = 1 degree the Monte Carlo covariance of the world point and the first-order J Sigma J^T (recon3d.se3.point_cov)
    differ by less than 3 % (Frobenius norm, relative). The sampling error of a covariance from M samples is about
    sqrt(2 / M) = 0.3 %; the neglected second-order terms are of order sr^2 = 3e-4.
 P2 (closed form) for every sr the Monte Carlo mean equals R E[exp(phi)] p + t, with E[exp(phi)] = c I and
    c = (1 + 2 (1 - sr^2) exp(-sr^2 / 2)) / 3 for an isotropic Gaussian rotation vector; within 4 Monte Carlo standard
    errors on each axis. First order predicts no shift of the mean at all.
Reported: the standard deviations along the ray and across it, Monte Carlo against first order, and 600 samples per case
in the sensor frame for the figure.
"""
import json, sys
from pathlib import Path
import numpy as np
from recon3d import se3
from recon3d.runrec import RunRecord

M = 200_000


def main(out):
    out = Path(out)
    with RunRecord(out, dict(M=M, st_m=0.01, sr_deg=[1, 10, 30], p=[20, 0, 0], seed=0)) as rec:
        rng = np.random.default_rng(0)
        T = se3.make(se3.exp_so3(np.radians(30) * np.array([0.6, 0.0, 0.8])), np.array([5.0, -3.0, 1.5])); p = np.array([20.0, 0, 0])
        R, t = T[:3, :3], T[:3, 3]; res = dict(rows=[]); samples = {}
        for sr_deg in (1, 10, 30):
            sr = np.radians(sr_deg); cov = np.diag([0.01 ** 2] * 3 + [sr ** 2] * 3)
            xi = rng.multivariate_normal(np.zeros(6), cov, M)
            x = np.stack([se3.apply(T @ se3.exp_se3(v), p) for v in xi])
            C_mc = np.cov(x.T); C_lin = se3.point_cov(T, cov, p)
            c = (1 + 2 * (1 - sr ** 2) * np.exp(-sr ** 2 / 2)) / 3; mean_pred = R @ (c * p) + t
            se = np.sqrt(np.diag(C_mc) / M); z = (x.mean(0) - mean_pred) / se
            loc = (x - t) @ R                                                              # back in the sensor frame
            along_mc, across_mc = loc[:, 0].std(), loc[:, 1:].std(0).mean()
            Cl = R.T @ C_lin @ R
            row = dict(sr_deg=sr_deg, frob_rel=float(np.linalg.norm(C_mc - C_lin) / np.linalg.norm(C_lin)),
                       mean_shift_m=float(np.linalg.norm(x.mean(0) - (R @ p + t))), mean_shift_pred_m=float((1 - c) * 20),
                       mean_z_max=float(np.abs(z).max()),
                       sd_along_m=dict(mc=float(along_mc), first_order=float(np.sqrt(Cl[0, 0]))),
                       sd_across_m=dict(mc=float(across_mc), first_order=float(np.sqrt((Cl[1, 1] + Cl[2, 2]) / 2))))
            res["rows"].append(row); samples[f"sr{sr_deg}"] = loc[:600].astype(np.float32)
        P1 = dict(frob_rel=res["rows"][0]["frob_rel"], PASS=bool(res["rows"][0]["frob_rel"] < 0.03))
        P2 = dict(z_max=[r["mean_z_max"] for r in res["rows"]], PASS=bool(all(r["mean_z_max"] < 4 for r in res["rows"])))
        res.update(P1=P1, P2=P2, PASS=bool(P1["PASS"] and P2["PASS"])); rec.extra["PASS"] = res["PASS"]
        (out / "cov.json").write_text(json.dumps(res, indent=1)); np.savez_compressed(out / "samples.npz", **samples)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
