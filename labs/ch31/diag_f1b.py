"""Second cause test for F1 of refine.py (H_gauge refuted: 4.08 cm after one rigid alignment against 3.02 cm injected).

    python -W error -m labs.ch31.diag_f1b OUT.json

Hypothesis H_twist: every sweep is de-skewed with the twist between its neighbours' poses, and with injected errors of
2 cm and 0.2 deg per sweep that twist is off by about 0.28 m/s and 2.8 deg/s, so every sweep, and both maps, are
distorted; registering distorted sweeps to distorted maps moves the poses away from the truth.
Test: the same smoke refinement from the same injected poses, but every sweep de-skewed with the true poses' twist
(diagnostic only). Rule, written before running: H_twist is supported if the median position error after refinement
is at most half the injected median (1.51 cm); refuted otherwise.
"""
import json, sys
from pathlib import Path

import numpy as np

from labs.ch31 import refine as RF
from labs.ch27 import register as RG
from recon3d import spires as SP

if __name__ == "__main__":
    ref = SP.tum(SP.seq_dir(RF.KEY) / "processed/trajectory/gt-tum.txt"); sw = SP.Sweeps(RF.KEY); RF._G["sw"] = sw
    ok = np.nonzero(np.isfinite(SP.interp(ref[0], ref[1], sw.t + 0.1)[:, 0, 0]) & np.isfinite(SP.interp(ref[0], ref[1], sw.t)[:, 0, 0]))[0]
    tb = sw.t[ok] + 0.05; Tb = SP.interp(ref[0], ref[1], tb); k = (tb >= tb[0] + 100) & (tb < tb[0] + 160); tb, Tb = tb[k], Tb[k]
    Xs = Tb @ SP.T_BASE_LIDAR; sid = np.searchsorted(sw.t, tb, "right") - 1; X0 = RF.inject(Xs)
    RF._G["deskew"] = Xs; Xr, rounds = RF.refine(tb, X0, sid)
    b, a = RF.pose_errors(Xs, X0), RF.pose_errors(Xs, Xr)
    res = dict(injected_median_m=b[0], injected_median_deg=b[1], refined_median_m=a[0], refined_median_deg=a[1], rounds=rounds,
               H_twist="supported" if a[0] <= b[0] / 2 else "refuted")
    print(json.dumps(res, indent=1)); Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
