"""Cause test for the full-walk failure of odom.py and of KISS-ICP (Chapter 28).

    python -W error -m labs.ch28.diag_turns RUN_DIR OUT_JSON

Observation: cv, cvi and KISS-ICP stay within 0.5 m of the reference for the first 240 s (first 60 s aligned), then
jump by metres within half a second (cv at 278 s and 323 s, KISS-ICP 39 deg at 272 s). The reference is smooth there
(no gaps above 0.15 s, speed 1.1-1.4 m/s) but turns at 55-79 deg/s, against a median of 17.8 deg/s.
Hypothesis: fast turns break the registration (constant-velocity prediction and de-skewing are wrong by several
degrees per sweep). Rule, written before running: over the whole walk, take every 0.5 s window (5 sweeps) whose
relative-pose error against the reference exceeds 1 m or 5 deg. Supported if at least 80 % of those windows, for cv and
for KISS-ICP each, contain a reference turn rate above 45 deg/s, and windows with such turn rates are at most 20 % of
all windows; refuted otherwise.
Result: refuted. Windows with a turn above 45 deg/s are 37 % of all; bad windows are about twice as common there (cv
48 % against 25 %, KISS-ICP 25 % against 11 %), but only 54-58 % of bad windows contain one.
Follow-up (not a rule): over 1 s windows the median rotation disagreement is 1.94 deg for cv against the reference,
2.01 deg for KISS-ICP, and 2.93 deg between cv and KISS-ICP, so the reference is not the outlier: both odometries
carry about 2 deg per second of rotation error. Cause still open.
"""
import json, sys
import numpy as np
from scipy.spatial.transform import Rotation
from recon3d import spires as SP


def main(run, out):
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    rate = np.degrees([np.linalg.norm(Rotation.from_matrix(T[i, :3, :3].T @ T[i + 1, :3, :3]).as_rotvec()) for i in range(len(T) - 1)]) / np.diff(ts)
    res = {}
    for v in ("cv", "cvi", "kiss"):
        t, E = SP.tum(f"{run}/{v}-tum.txt"); G = SP.interp(ts, T, t); rows = []
        for i in range(len(t) - 5):
            if not np.isfinite(G[i:i + 6, 0, 0]).all():
                continue
            D = np.linalg.inv(np.linalg.inv(G[i]) @ G[i + 5]) @ (np.linalg.inv(E[i]) @ E[i + 5])
            m = (ts[:-1] >= t[i]) & (ts[:-1] <= t[i + 5])
            rows.append((float(np.linalg.norm(D[:3, 3])), float(np.degrees(np.linalg.norm(Rotation.from_matrix(D[:3, :3]).as_rotvec()))), float(rate[m].max())))
        r = np.array(rows); bad = (r[:, 0] > 1) | (r[:, 1] > 5); fast = r[:, 2] > 45
        res[v] = dict(windows=len(r), bad=int(bad.sum()), bad_with_fast_turn=float(fast[bad].mean()) if bad.any() else None, fast_share=float(fast.mean()),
                      bad_rate_fast=float(bad[fast].mean()), bad_rate_slow=float(bad[~fast].mean()))
        print(v, res[v], flush=True)
    res["supported"] = bool(all(res[v]["bad"] and res[v]["bad_with_fast_turn"] >= 0.8 and res[v]["fast_share"] <= 0.2 for v in ("cv", "kiss")))
    print("supported", res["supported"])
    with open(out, "w") as fh:
        fh.write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
