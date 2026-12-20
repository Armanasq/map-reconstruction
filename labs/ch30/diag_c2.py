"""Cause test for C2's failure (smoke: median loop error 14.1 cm > 5 cm; rotation 0.44 deg and 97.5 % within
0.5 m / 5 deg passed).

    python -W error -m labs.ch30.diag_c2 OUT.json TRAJ_TUM LOOPS_JSON

Hypothesis H_blur: the submaps are blurred by the odometry's own pose errors between the five sweeps that make each
of them (Chapter 28 measured a median per-sweep error of the cv odometry of 15 cm against the reference), and the
registration of two blurred submaps inherits that error.
Test: the accepted loops of the run (LOOPS_JSON) are verified again with the same registration and three submaps:
  odometry   as in the lab (the baseline; must reproduce the run's median within 1 cm)
  single     the keyframe's own sweep only (no other pose enters)
  reference  the five sweeps placed with the reference's relative poses (diagnostic only; the lab never does this)
Rule, written before running: H_blur is supported if the single and reference medians are both at most 5 cm while
the odometry median is above 5 cm; refuted if the reference median is above 5 cm. Otherwise undecided.
Reported as well: the error split into the vertical and horizontal parts in the levelled frame of keyframe b.
"""
import json, sys
from pathlib import Path

import numpy as np

from labs.ch27 import register as RG
from labs.ch28 import odom as O
from labs.ch29 import lio as L
from labs.ch30 import loops as LP
from recon3d import spires as SP


def submap(k, mode):
    ts, Xs, sid = LP._G["ts"], LP._G["Xs"], LP._G["sid"]; ref = LP._G["ref"]; out = []
    rng = [k] if mode == "single" else range(max(k - 2, 1), min(k + 3, len(ts)))
    for i in rng:
        p, tau = O.sweep_points(LP._G["sw"][sid[i]]); t0 = float(np.median(tau))
        xi = O.log6(np.linalg.inv(Xs[i - 1]) @ Xs[i]) / (ts[i] - ts[i - 1]); ps = O.deskew(p, tau, t0, xi)
        if mode == "reference":
            G = SP.interp(ref[0], ref[1], [ts[k], ts[i]]) @ SP.T_BASE_LIDAR; D = np.linalg.inv(G[0]) @ G[1]
        else:
            D = np.linalg.inv(Xs[k]) @ Xs[i]
        out.append(ps @ D[:3, :3].T + D[:3, 3])
    R = LP.level(ts[k]); return O.voxel_down(np.vstack(out) @ R.T, 0.2), R


def main(out, traj, loops_json):
    ref = SP.tum(SP.seq_dir(LP.KEY) / "processed/trajectory/gt-tum.txt"); sw = SP.Sweeps(LP.KEY)
    tb, Tb = SP.tum(traj); Xs = Tb @ SP.T_BASE_LIDAR; rec = json.loads(Path(loops_json).read_text())
    if rec.get("smoke", True):
        k = tb < tb[0] + 300; tb, Xs = tb[k], Xs[k]
    sid = np.searchsorted(sw.t, tb, "right") - 1
    LP._init(LP.KEY, tb, Xs, sid, L.load_imu()); LP._G["ref"] = ref
    G = SP.interp(ref[0], ref[1], tb) @ SP.T_BASE_LIDAR; res = dict(loops=len(rec["loops"]))
    for mode in ("odometry", "single", "reference"):
        rows = []
        for lp in rec["loops"]:
            a, b = lp["a"], lp["b"]; LP._G["sub"] = {a: submap(a, mode), b: submap(b, mode)}
            _, _, T, fit = LP.verify((a, b, 0))
            E = np.linalg.inv(np.linalg.inv(G[b]) @ G[a]) @ T; Rb = LP._G["sub"][b][1]
            d = Rb @ (G[b][:3, :3].T @ (G[a][:3, 3] - G[b][:3, 3]) - T[:3, 3])        # error in b's levelled frame
            rows.append((*RG.err(np.linalg.inv(G[b]) @ G[a], T), abs(d[2]), float(np.hypot(d[0], d[1])), fit))
        r = np.array(rows); res[mode] = dict(median_m=float(np.median(r[:, 0])), median_deg=float(np.median(r[:, 1])),
                                             median_vertical_m=float(np.median(r[:, 2])), median_horizontal_m=float(np.median(r[:, 3])),
                                             median_fit=float(np.median(r[:, 4])))
        print(mode, res[mode], flush=True)
    o, s, f = res["odometry"]["median_m"], res["single"]["median_m"], res["reference"]["median_m"]
    res["verdict"] = "supported" if (s <= 0.05 and f <= 0.05 and o > 0.05) else ("refuted" if f > 0.05 else "undecided")
    print("H_blur", res["verdict"]); Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
