"""Cause test: why most smoke sweeps of the cv variant reach the 30-iteration cap (439 of 600; oracle 129).

    python -W error -m labs.ch28.diag_iters OUT_JSON

Hypothesis: the Gauss-Newton loop has converged but jitters by small steps as correspondences and the planarity
filter switch, so the 1e-4 stopping threshold is never met. Rule, written before running: run cv over the smoke's
first 300 sweeps with the step norms logged; among sweeps that reach the cap, supported if in at least 90 % of them the
last 5 step norms are all below 1e-3 and the pose moved less than 1 mm and 0.01 deg over the last 10 iterations;
refuted otherwise.
Result: refuted. 163 of 300 sweeps reached the cap; 49.7 % met the rule. The median capped sweep moved 0.52 mm and
0.002 deg over its last 10 iterations, but 10 % moved more than 4 mm (largest 174 mm, 0.93 deg).
Hypothesis 2 (--iters 100): the cap is too low; with 100 iterations, all else unchanged, at least 90 % of all 300
sweeps stop on the 1e-4 threshold. Supported if so; refuted otherwise.
Result: refuted. 59.7 % stopped on the threshold; 121 of 300 reached 100 iterations.
Hypothesis 3 (--freeze 10): the correspondences and the planarity filter switch between iterations, so the objective
keeps changing. With matches, normals and plane points frozen after iteration 10 (cap 30), supported if at least 90 %
of the 300 sweeps stop on the threshold; refuted otherwise.
Result: supported. All 300 stopped on the threshold, none at the cap.
"""
import json, sys
import numpy as np
from scipy.spatial.transform import Rotation
from labs.ch28 import odom as O
from recon3d import spires as SP

LOG = []
FREEZE = int(sys.argv[sys.argv.index("--freeze") + 1]) if "--freeze" in sys.argv else 0


def register(src, M, X0):
    X = X0.copy(); steps = []; poses = [X.copy()]; frozen = None
    for it in range(O.ITERS):
        q = src @ X[:3, :3].T + X[:3, 3]
        if frozen is None:
            d, j = M.tree.query(q, k=O.KNN, distance_upper_bound=O.MAXD); ok = np.isfinite(d).all(1)
            if ok.sum() < 50:
                break
            nb = M.pts[j[ok]]; mu = nb.mean(1); C = np.einsum("nki,nkj->nij", nb - mu[:, None], nb - mu[:, None])
            w_, V = np.linalg.eigh(C); n = V[:, :, 0]; flat = w_[:, 0] < 0.1 * w_[:, 1]
            sel = np.nonzero(ok)[0][flat]; n = n[flat]; mu = mu[flat]
            if FREEZE and it + 1 >= FREEZE:
                frozen = (sel, n, mu)
        else:
            sel, n, mu = frozen
        qo = q[sel]
        r = np.einsum("ni,ni->n", qo - mu, n); A = np.hstack([np.cross(qo, n), n])
        w = np.where(np.abs(r) <= O.HUBER, 1.0, O.HUBER / np.abs(r))
        H = A.T @ (A * w[:, None]); g = A.T @ (w * r); dx = -np.linalg.solve(H + 1e-9 * np.eye(6), g)
        X = O.exp6(dx) @ X; steps.append(float(np.linalg.norm(dx))); poses.append(X.copy())
        if np.linalg.norm(dx) < 1e-4:
            break
    if len(steps) >= O.ITERS:
        D = np.linalg.inv(poses[-11]) @ poses[-1]
        LOG.append(dict(last5=steps[-5:], move_mm=1e3 * float(np.linalg.norm(D[:3, 3])),
                        move_deg=float(np.degrees(np.linalg.norm(Rotation.from_matrix(D[:3, :3]).as_rotvec())))))
    return X, it + 1


def main(out):
    O.register = register
    if "--iters" in sys.argv:
        O.ITERS = int(sys.argv[sys.argv.index("--iters") + 1])
    ref = SP.tum(SP.seq_dir(O.KEY) / "processed/trajectory/gt-tum.txt"); sw = SP.Sweeps(O.KEY)
    ok = np.nonzero(np.isfinite(SP.interp(ref[0], ref[1], sw.t)[:, 0, 0]))[0]
    O.run("cv", list(range(ok[0], ok[0] + 300)), sw, ref, log=lambda *a, **k: None)
    good = [max(r["last5"]) < 1e-3 and r["move_mm"] < 1 and r["move_deg"] < 0.01 for r in LOG]
    res = dict(freeze=FREEZE, iters=O.ITERS, sweeps=300, stopped_on_threshold=float(1 - len(LOG) / 300), at_cap=len(LOG), share=float(np.mean(good)) if LOG else None,
               median_last_step=float(np.median([r["last5"][-1] for r in LOG])) if LOG else None,
               median_move_mm=float(np.median([r["move_mm"] for r in LOG])) if LOG else None,
               median_move_deg=float(np.median([r["move_deg"] for r in LOG])) if LOG else None, rows=LOG)
    res["supported"] = bool(LOG and res["share"] >= 0.9) if (O.ITERS == 30 and not FREEZE) else bool(res["stopped_on_threshold"] >= 0.9)
    print({k: v for k, v in res.items() if k != "rows"})
    with open(out, "w") as fh:
        fh.write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
