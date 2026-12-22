"""Chapter 29, cause test: what does an absolute pose factor on every sweep do to the odometry and to its stated certainty?

    python -W error -m labs.ch29.diag_prior OUT_JSON [--smoke]

lio.py gives each state X(k) the registered pose as a PriorFactorPose3 with 2 cm and 0.2 deg, and the first state a tilt
known to 0.001 rad. The registration is to a map built from earlier estimates, so its result is relative to that map and
drifts with it. Four runs over the same sweeps, everything else unchanged:
  A  as published
  B  the registered pose as a factor between X(k-1) and X(k), same standard deviations
  C  as A, first roll and pitch known to 3 deg only (the mean specific force while walking is not gravity)
  D  B and C together
Reported: ATE after alignment over all scored sweeps; the error of the last pose after aligning the first ten seconds; the
estimator's own standard deviation of that pose (position, root of the trace); their ratio.

Written before the first run (120 s; smoke 20 s):
 H_sure (certainty): in A the stated standard deviation of position at the end is at most 4 cm, and in B at least 5 times
   A's. Supported if both hold.
 H_track (trajectory): the choice of factor changes the ATE by more than 10 % of A's. Prediction: it does not, because the
   registration already ties each pose to the map in both.
 H_tilt: C changes the ATE by more than 10 % of A's. No prediction.
Known answer: A must reproduce the first poses of the published full run (results of lio.py) to 1e-6 m.
"""
import json, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from gtsam.symbol_shorthand import X
from scipy.spatial.transform import Rotation
from labs.ch28 import odom as O
from labs.ch29 import lio as L
from recon3d import spires as SP

RUNS = dict(A=dict(), B=dict(relative=True), C=dict(tilt0=np.radians(3)), D=dict(relative=True, tilt0=np.radians(3)))


def one(job):
    name, n = job; sw = SP.Sweeps(L.KEY); imu = L.load_imu(L.KEY); ref = SP.tum(SP.seq_dir(L.KEY) / "processed/trajectory/gt-tum.txt")
    first = np.nonzero(np.isfinite(SP.interp(ref[0], ref[1], sw.t)[:, 0, 0]))[0][0]; idx = list(range(first, first + n))
    t0 = float(np.median(O.sweep_points(sw[idx[0]])[1]))
    start = lambda R0: dict(L.start_velocity(sw, idx, 0, R0, t0), **RUNS[name])
    ts, Xs = L.run("lio", idx, sw, imu, log=lambda *a, **k: None, start=start); e = L.run.last
    S = e.isam.marginalCovariance(X(e.k)); Tb = O.to_base(Xs); sc = O.score(ts, Tb, ref)
    G = SP.interp(ref[0], ref[1], ts); ok = np.isfinite(G[:, 0, 0]); near = ok & (ts < ts[0] + 10)       # align on the first ten seconds
    a, b = Tb[near][:, :3, 3], G[near][:, :3, 3]; U, _, Vt = np.linalg.svd((b - b.mean(0)).T @ (a - a.mean(0)))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt; end = np.nonzero(ok)[0][-1]
    err = float(np.linalg.norm(R @ (Tb[end, :3, 3] - a.mean(0)) + b.mean(0) - G[end, :3, 3]))
    return name, dict(ate_m=sc["ate_m"], end_error_m=err, stated_sd_m=float(np.sqrt(np.trace(S[3:, 3:]))), stated_sd_deg=float(np.degrees(np.sqrt(np.trace(S[:3, :3])))),
                      bias_g=np.round(e.bias.gyroscope(), 5).tolist()), np.c_[ts, Tb[:, :3, 3]]


def main(out, smoke):
    n = 200 if smoke else 1200
    with get_context("spawn").Pool(4) as p:
        got = p.map(one, [(k, n) for k in RUNS], chunksize=1)
    pub = np.loadtxt("results/ch29/full/lio-tum.txt")[:n]; r = {k: v for k, v, _ in got}; A = got[0][2]
    m = min(len(A), 50); known = float(np.abs(A[:m, 1:4] - pub[:m, 1:4]).max())
    res = dict(sweeps=n, runs=r, known_answer_m=known, KNOWN=bool(known < 1e-6),
               H_sure=bool(r["A"]["stated_sd_m"] <= 0.04 and r["B"]["stated_sd_m"] >= 5 * r["A"]["stated_sd_m"]),
               H_track=bool(abs(r["B"]["ate_m"] / r["A"]["ate_m"] - 1) > 0.10), H_tilt=bool(abs(r["C"]["ate_m"] / r["A"]["ate_m"] - 1) > 0.10))
    Path(out).write_text(json.dumps(res, indent=1))
    for k, v in r.items():
        print(k, {q: (round(w, 4) if isinstance(w, float) else w) for q, w in v.items()}, "end error / stated", round(v["end_error_m"] / v["stated_sd_m"], 1))
    print({k: v for k, v in res.items() if k != "runs"})


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
