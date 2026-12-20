"""Cause test for check L3 of lio.py (written before running).

Smoke: on the constructed fast-turning sequence lio ends 6.3 cm and 0.064 deg from the known final pose (criterion
5 cm, 0.5 deg): L3 FAIL on translation. The estimator starts at 0 m/s (prior sigma 1 m/s); the path moves at 1.2 m/s.
Hypothesis H_v0: the wrong start velocity distorts the first sweeps (de-skewing, prediction), the map keeps that
distortion, and later sweeps register to it. Rule: run the same sequence (same seed) with the start velocity prior set
to the true velocity (sigma 0.01 m/s). Supported if the final translation error falls below 2.5 cm; refuted if it
stays at or above 5 cm; undecided in between.

    python -W error -m labs.ch29.diag_l3 OUT_JSON
"""
import json, sys
import numpy as np
from labs.ch29 import lio as L
from recon3d import spires as SP


def main(out):
    sw = SP.Sweeps("kb04"); ref = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    ok = np.nonzero(np.isfinite(SP.interp(ref[0], ref[1], sw.t)[:, 0, 0]))[0]; i = int(ok[0] + 300)   # the smoke's middle sweep
    base = L.synthetic(sw, i)
    true_v = L.synthetic(sw, i, start=lambda R0: dict(v0=R0 @ np.array([1.2, 0, 0]), sv0=0.01))
    r = dict(sweep=i, default_start=base, true_start_velocity=true_v)
    e = true_v["final_t_m"]; r["H_v0"] = "supported" if e < 0.025 else ("refuted" if e >= 0.05 else "undecided")
    print(json.dumps(r, indent=1))
    with open(out, "w") as fh:
        json.dump(r, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
