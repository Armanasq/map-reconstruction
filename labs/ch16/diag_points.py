"""Cause test for the control's precision in the Chapter 16 lab: 0.553 on the full sequence, 0.814 on the smoke run.

    python -m labs.ch16.diag_points OUT.json

The control is one point per 5 cm voxel, each counted once. Chapter 15 counted one point per 1 cm voxel and got 0.807.
Hypothesis, written before running: a voxel on a wall gathers returns from every sweep, while a voxel that a passer-by,
a branch or a mixed edge touched once also counts once, so equal weighting gives the stray voxels more weight the more
sweeps are added. Predictions: (a) unweighted precision falls as sweeps are added (every 100th, 20th, 4th, all);
(b) precision weighted by each voxel's return count stays at or above 0.80 on all sweeps.
Also reported: the share of voxels holding a single return, and their precision.
Outcome: (a) and (b) held, which shows that the way of counting lowers the precision. What the voxels with few returns
hold (people, branches, mixed edges, range noise, pose error) was not tested. Of all voxels that miss the survey, 53 %
lie 5 to 10 cm from it (labs/ch16/units.py).
"""
import json, sys
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz
import labs.ch15.accumulate as A
from labs.ch16 import surfaces as M


def main(path):
    M.init(); TS, TT, SW = A.TS, A.TT, A.SW
    cov = np.nonzero(np.isfinite(S.interp(TS, TT, SW.t)[:, 0, 0]) & np.isfinite(S.interp(TS, TT, SW.t + 0.11)[:, 0, 0]))[0]
    G = xyz(read_pcd(S.tls_path("kb04"))).astype(np.float64); tg = cKDTree(G); del G
    out = {}; tmp = M.Path(path).parent / "diag_points_tmp"
    for every in (100, 20, 4, 1):
        idx = cov[::every]; kept, R = M.build(tmp, idx, set(idx.tolist()), M.V5)
        P = np.concatenate([r["p"] for r in R]); n = np.concatenate([r["n"] for r in R]).astype(float); del R
        hit = tg.query(P, distance_upper_bound=M.TAU, workers=-1)[0] < M.TAU
        one = n == 1
        out[every] = dict(sweeps=len(idx), returns=int(kept), voxels=len(P), unweighted=float(hit.mean()),
                          weighted=float((hit * n).sum() / n.sum()), single_return_share=float(one.mean()),
                          single_return_precision=float(hit[one].mean()), multi_return_precision=float(hit[~one].mean()))
        print(every, out[every], flush=True)
    u = [out[e]["unweighted"] for e in (100, 20, 4, 1)]
    out["a_falls"] = bool(all(x > y for x, y in zip(u, u[1:]))); out["b_weighted_full"] = bool(out[1]["weighted"] >= 0.80)
    M.shutil.rmtree(tmp, ignore_errors=True)
    M.Path(path).write_text(json.dumps(out, indent=1)); print(out["a_falls"], out["b_weighted_full"])


if __name__ == "__main__":
    main(sys.argv[1])
