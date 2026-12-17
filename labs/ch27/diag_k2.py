"""Cause test for check K2 of register.py (smoke: point-to-plane at k = 1 differs from the reference by a median
0.51 deg, criterion 0.3 deg; point-to-plane and generalised ICP agree within 0.06 deg; the difference is smaller at
k = 10).

    python -W error -m labs.ch27.diag_k2 OUT_JSON

Hypothesis H1: a pull towards zero motion. Consecutive sweeps sample the scene along the same rings, so the nearest
target point of a source point tends to be the same beam's point, and the cost has a spurious minimum near the
identity that drags the estimate back along the true motion.
Rule, written before running: 40 sweep pairs at k = 1 spread over the walk, p2l from the reference guess (settings
of register.py). Let e = log(Tref^-1 T) (rotation part) and u the unit rotation vector of Tref. H1 is supported if
e.u < 0 in at least 80 % of pairs and the median of -e.u / |e| is at least 0.5; refuted otherwise. The translation
error is reported the same way (not part of the rule).
Result: refuted. e.u < 0 in 47.5 % of 40 pairs, median -e.u/|e| = -0.01; median error 0.27 deg (the smoke's 0.51
came from 4 pairs).

Hypothesis H2 (diag_k2b.py): the reference relative pose carries independent per-sweep error, because the dataset
made each reference pose by its own ICP registration of the sweep to the survey (Tao et al. 2025, p. 9).
"""
import json, sys
import numpy as np
from scipy.spatial.transform import Rotation

from labs.ch27 import register as R
from recon3d import spires as SP


def main(out):
    R._init(); n = len(R._G["sw"])
    ok = [i for i in range(n - 1) if np.isfinite(SP.interp(R._G["ts"], R._G["T"], [R._G["sw"].t[i], R._G["sw"].t[i + 1]])).all()]
    src = [ok[int(j)] for j in np.linspace(0, len(ok) - 1, 42)[1:-1]]; rows = []
    for i in src:
        ps, Gs = R.sweep(i); pt, Gt = R.sweep(i + 1)
        S, Tt = R.cloud(ps, R.VOX), R.cloud(pt, R.VOX); Tref = np.linalg.inv(Gt) @ Gs
        T = R.local("p2l", S, Tt, Tref); D = np.linalg.inv(Tref) @ T
        e = Rotation.from_matrix(D[:3, :3]).as_rotvec(); w = Rotation.from_matrix(Tref[:3, :3]).as_rotvec(); u = w / np.linalg.norm(w)
        et = D[:3, 3]; v = Tref[:3, 3] / np.linalg.norm(Tref[:3, 3])
        rows.append(dict(i=i, err_deg=float(np.degrees(np.linalg.norm(e))), along_deg=float(np.degrees(e @ u)), motion_deg=float(np.degrees(np.linalg.norm(w))),
                         err_t=float(np.linalg.norm(et)), along_t=float(et @ v), motion_t=float(np.linalg.norm(Tref[:3, 3]))))
        print(rows[-1], flush=True)
    a = np.array([r["along_deg"] for r in rows]); m = np.array([r["err_deg"] for r in rows])
    res = dict(rows=rows, share_negative=float((a < 0).mean()), median_share_along=float(np.median(-a / m)),
               median_err_deg=float(np.median(m)), median_along_t_over_err_t=float(np.median([-r["along_t"] / r["err_t"] for r in rows])))
    res["supported"] = bool(res["share_negative"] >= 0.8 and res["median_share_along"] >= 0.5)
    print({k: v for k, v in res.items() if k != "rows"})
    with open(out, "w") as fh:
        fh.write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
