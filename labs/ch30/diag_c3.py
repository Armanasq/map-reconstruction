"""Cause test for C3's failure (smoke: GNC ATE 0.62 m without the 20 false loops, 28.6 m with them).

    python -W error -m labs.ch30.diag_c3 OUT.json TRAJ_TUM LOOPS_JSON

Two hypotheses, both read from the weights GNC ends with (1 = inlier, 0 = outlier) in the run with the false loops:
 G_odo   GNC (truncated least squares) treats every factor as a possible outlier, so it switches off odometry factors
         (or the prior) and the graph falls apart. Supported if any odometry factor or the prior ends with weight
         below 0.5.
 G_false GNC keeps false loops. Supported if any of the 20 false loops ends with weight at or above 0.5.
Control, written before running: if G_odo is supported, the same graph with the odometry factors and the prior
declared known inliers (GncParams.setKnownInliers) must give an ATE within 10 % of the run without false loops.
The verified loops are recomputed with the lab's own functions and the same seeds.

Part 2, added after part 1 (G_odo and G_false supported, control failed: 0.876 m against 0.616 m), rules written
before running it:
 R_edge  the odometry factors that GNC switches off without any false loop are odometry failures: supported if every
         one of them has a reference translation error above the 99th percentile of all odometry factors' errors
         (the reference's relative pose of the same two keyframes; diagnostic only)
 C3_known C3's rule applied with the odometry and the prior as known inliers in both runs: |ATE with the false loops -
         ATE without| <= 10 % of ATE without
"""
import json, sys
from pathlib import Path

import gtsam
import numpy as np

from labs.ch28 import odom as O
from labs.ch29 import lio as L
from labs.ch30 import loops as LP
from recon3d import spires as SP


def solve(Xk, loops, known=False):
    g = gtsam.NonlinearFactorGraph(); v = gtsam.Values(); nm = gtsam.noiseModel.Diagonal.Sigmas(LP.SIG)
    g.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(Xk[0]), gtsam.noiseModel.Diagonal.Sigmas(np.r_[[1e-4] * 6])))
    for i in range(len(Xk)):
        v.insert(i, gtsam.Pose3(Xk[i]))
        if i:
            g.add(gtsam.BetweenFactorPose3(i - 1, i, gtsam.Pose3(np.linalg.inv(Xk[i - 1]) @ Xk[i]), nm))
    for a, b, T in loops:
        g.add(gtsam.BetweenFactorPose3(b, a, gtsam.Pose3(T), nm))
    p = gtsam.GncLMParams(); p.setLossType(gtsam.GncLossType.TLS)
    if known:
        p.setKnownInliers(list(range(len(Xk))))                                   # prior (0) and odometry (1..n-1)
    opt = gtsam.GncLMOptimizer(g, v, p); r = opt.optimize()
    return np.array([r.atPose3(i).matrix() for i in range(len(Xk))]), np.asarray(opt.getWeights())


def main(out, traj, loops_json):
    ref = SP.tum(SP.seq_dir(LP.KEY) / "processed/trajectory/gt-tum.txt"); sw = SP.Sweeps(LP.KEY)
    tb, Tb = SP.tum(traj); Xs = Tb @ SP.T_BASE_LIDAR; rec = json.loads(Path(loops_json).read_text())
    if rec.get("smoke", True):
        k = tb < tb[0] + 300; tb, Xs = tb[k], Xs[k]
    sid = np.searchsorted(sw.t, tb, "right") - 1; kf = LP.keyframes(tb, Xs); kidx = {int(k): n for n, k in enumerate(kf)}
    LP._init(LP.KEY, tb, Xs, sid, L.load_imu())
    LP._G["sub"] = {k: LP.submap(k) for k in {x for lp in rec["loops"] for x in (lp["a"], lp["b"])}}
    acc = []
    for lp in rec["loops"]:
        a, b, T, fit = LP.verify((lp["a"], lp["b"], 0)); acc.append((kidx[a], kidx[b], T))
    Xk = Xs[kf]; rng = np.random.default_rng(3003); false = []
    while len(false) < 20:
        a, b = rng.integers(0, len(kf), 2)
        if np.linalg.norm(Xk[a, :3, 3] - Xk[b, :3, 3]) > 20:
            false.append((int(a), int(b), np.eye(4)))
    n = len(Xk); res = dict(keyframes=n, verified=len(acc))
    ate = lambda Xg: O.score(tb, O.to_base(LP.corrected(Xs, kf, Xg)), ref)["ate_m"]
    X0, w0 = solve(Xk, acc); X1, w1 = solve(Xk, acc + false); X2, w2 = solve(Xk, acc + false, known=True)
    res["ate"] = dict(gnc=ate(X0), gnc_false20=ate(X1), gnc_false20_known=ate(X2))
    res["weights_false20"] = dict(prior=float(w1[0]), odometry_below_half=int((w1[1:n] < 0.5).sum()), odometry=n - 1,
                                  verified_below_half=int((w1[n:n + len(acc)] < 0.5).sum()), false_at_or_above_half=int((w1[n + len(acc):] >= 0.5).sum()))
    res["weights_no_false"] = dict(odometry_below_half=int((w0[1:n] < 0.5).sum()), verified_below_half=int((w0[n:] < 0.5).sum()))
    res["weights_false20_known"] = dict(verified_below_half=int((w2[n:n + len(acc)] < 0.5).sum()), false_at_or_above_half=int((w2[n + len(acc):] >= 0.5).sum()))
    X3, w3 = solve(Xk, acc, known=True); res["ate"]["gnc_known"] = ate(X3)
    res["weights_no_false_known"] = dict(verified_below_half=int((w3[n:] < 0.5).sum()))
    G = SP.interp(ref[0], ref[1], tb[kf]) @ SP.T_BASE_LIDAR; e = []
    for i in range(1, n):
        e.append(np.linalg.norm((np.linalg.inv(np.linalg.inv(G[i - 1]) @ G[i]) @ (np.linalg.inv(Xk[i - 1]) @ Xk[i]))[:3, 3]) if np.isfinite(G[[i - 1, i], 0, 0]).all() else np.nan)
    e = np.array(e); off = np.nonzero(w0[1:n] < 0.5)[0]; p99 = float(np.nanpercentile(e, 99))
    res["R_edge_detail"] = dict(p99_m=p99, median_m=float(np.nanmedian(e)), switched_off=[dict(edge=int(i + 1), t_s=float(tb[kf[i + 1]] - tb[0]), error_m=float(e[i])) for i in off])
    res["R_edge"] = "supported" if len(off) and all(e[i] > p99 for i in off) else "refuted"
    res["C3_known_PASS"] = bool(abs(res["ate"]["gnc_false20_known"] - res["ate"]["gnc_known"]) <= 0.1 * res["ate"]["gnc_known"])
    W = res["weights_false20"]
    res["G_odo"] = "supported" if (W["prior"] < 0.5 or W["odometry_below_half"] > 0) else "refuted"
    res["G_false"] = "supported" if W["false_at_or_above_half"] > 0 else "refuted"
    res["control_PASS"] = bool(abs(res["ate"]["gnc_false20_known"] - res["ate"]["gnc"]) <= 0.1 * res["ate"]["gnc"])
    print(json.dumps(res, indent=1)); Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
