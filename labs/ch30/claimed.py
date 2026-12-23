"""Chapter 30.2: are the uncertainties right once every sigma is divided by the factor the graph's own cost suggests?

    python -W error -m labs.ch30.claimed OUT_JSON

The graph of the LiDAR-inertial walk, all 166 loops, plain least squares. The cost gives a factor sqrt(cost / freedom) for the sigmas. With the covariances
scaled by it, the claimed uncertainty of the pose of keyframe i + n seen from keyframe i (root of the trace of the translation block) is compared with the
real error against the reference, both as root mean squares over 60 start keyframes spread through the walk. The same for the odometry steps alone.
Written before the run: a claim is called right within a factor of 1.5. Known answer: the factor is 1 / 6.8, as Section 30.2 prints.
"""
import json, sys
from pathlib import Path

import numpy as np

from recon3d import spires as SP
from recon3d.graph import Edge, log, odometry_edges, solve
from recon3d.se3 import inv


def main(out):
    z = np.load("results/ch30/full/lio/loops.npz"); X = z["Xk"]; sigma = np.r_[[0.05] * 3, np.radians([0.5] * 3)]
    R = SP.interp(*SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"), z["t"]) @ SP.T_BASE_LIDAR
    steps = odometry_edges(X, sigma); loops = [Edge(int(b), int(a), T, sigma, True) for (a, b), T in zip(z["loops"], z["T"])]
    full, chain = solve(steps + loops, X), solve(steps, X); k2 = full.cost / full.freedom; n = len(X)
    res = dict(sigmas_too_large_by=float(1 / np.sqrt(k2)), rows={})
    for name, s in (("all loops", full), ("steps only", chain)):
        for lag in (5, 10, 20, 50, 100, 200, 400):
            first = np.unique(np.linspace(0, n - 1 - lag, 60).astype(int))
            real = [log(inv(inv(R[i]) @ R[i + lag]) @ inv(s.X[i]) @ s.X[i + lag])[:3] for i in first]
            claim = [np.trace(s.relative_covariance(int(i), int(i) + lag)[:3, :3]) * k2 for i in first]
            a, b = np.sqrt(np.mean(np.sum(np.square(real), 1))), np.sqrt(np.mean(claim))
            res["rows"][f"{name}|{lag}"] = dict(real_m=float(a), claimed_m=float(b), claimed_over_real=float(b / a), right=bool(1 / 1.5 <= b / a <= 1.5))
    Path(out).write_text(json.dumps(res, indent=1)); print(res["sigmas_too_large_by"]); [print(f"{k:18s} real {v['real_m']:.3f} claimed {v['claimed_m']:.3f} ratio {v['claimed_over_real']:.2f} {v['right']}") for k, v in res["rows"].items()]


if __name__ == "__main__":
    main(sys.argv[1])
