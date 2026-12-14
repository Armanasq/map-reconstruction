"""Cause test: why only 55 % of fused 5 cm voxel centroids lie within 5 cm of the survey (full run), against 81 % for 60 sweeps.

    python -m labs.ch01.diag_accum RUN_DIR

Hypotheses, each a split of the same distances (capped at 1 m in accum.npz):
 H_cov    survey does not cover the voxel: distance at the 1 m cap.
 H_sparse voxels hit by few returns (transients, mixed edges, long-range scatter) carry the excess.
 H_range  voxels far from every pose of the path were only seen at long range, where angular error and footprint grow.
 H_vert   height above the path (roofs, trees seen from below).
Bookkeeping check first: the unsplit share must reproduce stats.json exactly.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

run = Path(sys.argv[1]); st = json.loads((run / "stats.json").read_text())
a = np.load(run / "accum.npz"); tr = np.load(run / "traj.npz")
x = a["xyz"].astype(np.float64) + a["offset"]; d = a["dist"]; c = a["count"]
assert abs(float((d <= 0.05).mean()) - st["accum_dist_to_tls"]["share_le_5cm"]) < 1e-9, "bookkeeping"
path = tr["p"].astype(np.float64)
rng, _ = cKDTree(path).query(x, workers=-1)
zrel = x[:, 2] - np.median(path[:, 2])

def summary(m):
    w = c[m]
    return dict(voxel_share=float(m.mean()), return_share=float(w.sum() / c.sum()),
                le5_voxels=float((d[m] <= 0.05).mean()) if m.any() else None,
                le5_returns=float(w[d[m] <= 0.05].sum() / w.sum()) if m.any() else None,
                median_cm=float(np.median(d[m]) * 100) if m.any() else None)

res = {"all": summary(np.ones(len(d), bool)),
       "H_cov": {"capped_1m": summary(d >= 0.999), "covered": summary(d < 0.999)}}
res["H_sparse"] = {f"count_{lo}-{hi}": summary((c >= lo) & (c <= hi)) for lo, hi in ((1, 1), (2, 4), (5, 19), (20, 99), (100, 10**9))}
res["H_range"] = {f"path_dist_{lo}-{hi}m": summary((rng >= lo) & (rng < hi)) for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 1e9))}
res["H_vert"] = {f"z_{lo}-{hi}m": summary((zrel >= lo) & (zrel < hi)) for lo, hi in ((-1e9, -1), (-1, 3), (3, 10), (10, 1e9))}
out = run / "diag_accum.json"; out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
