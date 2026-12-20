"""Fourth cause test for F1 of refine.py (H_gauge, H_twist, H_degen refuted).

    python -W error -m labs.ch31.diag_f1d OUT.json

Observation that led here (hands-on page, same 60 s): the map made with the reference poses is 36.9 mm thick; after
refinement from the injected poses it is 33.2 mm, thinner than with the true poses.
Hypothesis H_cost: the true poses are not a fixed point of the refinement; registering every sweep to the other
parity's map moves the poses away from the truth even when they start there.
Test: the same smoke refinement (602 sweeps, 3 rounds) started at the reference poses, no injected error. Rule,
written before running: H_cost is supported if the median position error after refinement is at least half the
injected median of F1 (1.51 cm); refuted if it is at most 0.5 cm; undecided in between.
"""
import json, sys
from pathlib import Path

import numpy as np

from labs.ch31 import refine as RF
from recon3d import spires as SP

if __name__ == "__main__":
    ref = SP.tum(SP.seq_dir(RF.KEY) / "processed/trajectory/gt-tum.txt"); sw = SP.Sweeps(RF.KEY); RF._G["sw"] = sw
    ok = np.nonzero(np.isfinite(SP.interp(ref[0], ref[1], sw.t + 0.1)[:, 0, 0]) & np.isfinite(SP.interp(ref[0], ref[1], sw.t)[:, 0, 0]))[0]
    tb = sw.t[ok] + 0.05; k = (tb >= tb[0] + 100) & (tb < tb[0] + 160); tb = tb[k]
    Xs = SP.interp(ref[0], ref[1], tb) @ SP.T_BASE_LIDAR; sid = np.searchsorted(sw.t, tb, "right") - 1
    Xr, rounds = RF.refine(tb, Xs.copy(), sid); a = RF.pose_errors(Xs, Xr)
    res = dict(sweeps=len(tb), refined_median_m=a[0], refined_median_deg=a[1], rounds=rounds,
               thickness_before_mm=RF.thickness(tb, Xs, sid)["median_mm"], thickness_after_mm=RF.thickness(tb, Xr, sid)["median_mm"])
    res["H_cost"] = "supported" if a[0] >= 0.0151 else ("refuted" if a[0] <= 0.005 else "undecided")
    print(json.dumps({k_: v for k_, v in res.items() if k_ != "rounds"}, indent=1)); Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
