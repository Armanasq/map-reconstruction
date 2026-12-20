"""Cause test for J1 and J2 of inject.py on the smoke run (J1 ratio 0.81, J2 per-axis std 0.018-0.020 m white and
0.006-0.014 m slow, lag-1 0.02-0.09 white and 0.90-0.98 slow).

    python -W error -m labs.ch31.diag_j RUNS_DIR OUT.json [--smoke]

Hypothesis H_n: both checks are computed over the sweeps that hold the region's returns, about 60 on the smoke run;
with so few draws, weighted by each sweep's returns, a sample mean square wanders by more than 2 %, and the slow series
over a short stretch has neither its full spread nor its full-series lag-1. Rules, written before running:
 J1 part supported if, over 20 seeds of the white draw, the mean of observed / predicted is within 1 +- 0.02 and the
    smoke's 0.81 lies inside the 5-95 % range of the 20 ratios
 J2 part supported if, over all sweeps of the seed-3100 draw, every per-axis std is within 5 % of 2 cm for both types,
    white lag-1 is below 0.05 and slow lag-1 above 0.95 on every axis
"""
import json, sys
from pathlib import Path

import numpy as np

import labs.ch15.accumulate as A
import labs.ch16.surfaces as M
import labs.ch20.obs as O
from labs.ch31 import inject as I


def main(runs, out, smoke):
    tag = "smoke" if smoke else "full"; root = Path(runs) / "ch20/obs"; k = 1 if smoke else 4; A.init(); M.init(root / tag)
    sqs, *_ = O.prepare(root, root / tag, smoke, np.random.default_rng(2000), O.chapter18_records(runs, tag))
    G = O.G; C = G["pose"]["c"]; nsw = len(C); in_reg = np.any([O.in_square(q) for q in sqs], 0)
    rows = np.nonzero(O.rows_for("static", k, 0) & in_reg)[0]
    sub = rows[np.random.default_rng(3101).choice(len(rows), min(len(rows), 2_000_000), replace=False)]
    Q0, _, _ = O.condition("static", sub); ok0 = np.isfinite(Q0[:, 0]); res = dict(sweeps_used=int(len(np.unique(G["s"][rows]))), sweeps_all=nsw)
    ratios = []
    for seed in range(3200, 3220):
        zt, zr = I.draws(nsw, seed); I.set_pose("white", 0.02, zt, zr, C)
        Q1, _, _ = O.condition("pose", sub); ok = ok0 & np.isfinite(Q1[:, 0])
        r2 = ((Q0[ok] - C[G["s"][sub][ok]]) ** 2).sum(1); sr = np.radians(I.RDEG_PER_M * 0.02)
        ratios.append(float(((Q1[ok] - Q0[ok]) ** 2).sum(1).mean() / (3 * 0.02 ** 2 + 2 * sr ** 2 * r2.mean())))
    lo, hi = np.percentile(ratios, [5, 95])
    res["J1"] = dict(ratios=ratios, mean=float(np.mean(ratios)), p5=float(lo), p95=float(hi),
                     supported=bool(abs(np.mean(ratios) - 1) <= 0.02 and lo <= 0.81 <= hi))
    zt0, zr0 = I.draws(nsw); j2 = {}
    for kind in ("white", "slow"):
        zt, _ = I.set_pose(kind, 0.02, zt0, zr0, C); t = G["pose"]["t"]
        j2[kind] = dict(std_m=t.std(0).tolist(), lag1=[float(np.corrcoef(zt[:-1, i], zt[1:, i])[0, 1]) for i in range(3)])
    res["J2"] = dict(**j2, supported=bool(all(abs(np.array(j2[x]["std_m"]) / 0.02 - 1).max() <= 0.05 for x in j2)
                                          and max(abs(np.array(j2["white"]["lag1"]))) < 0.05 and min(j2["slow"]["lag1"]) > 0.95))
    print(json.dumps(res, indent=1)); Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--smoke" in sys.argv)
