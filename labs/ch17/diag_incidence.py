"""Chapter 17: cause test of the smoke result that carving lowered precision (0.814 to 0.802).

    python -m labs.ch17.diag_incidence OUT_JSON

Same 60 sweeps, control and carving as labs.ch17.carve --smoke. Incidence is the angle between a control point's PCA
normal (20 neighbours) and the direction to its mean sensor origin; "good" means within 5 cm of the survey. Prediction written before running: removed points within
5 cm of the survey have a median incidence angle above 70 deg, and the removal share above 75 deg is at least twice the
share below 45 deg."""
import json, sys, tempfile, numpy as np, labs.ch17.carve as C, labs.ch16.surfaces as M, labs.ch15.accumulate as A
from pathlib import Path
from scipy.spatial import cKDTree
import recon3d.spires as S
from recon3d.pcd import read_pcd, xyz
out = Path(tempfile.mkdtemp()); M.init(out); C.w_init()
SW, TS, TT = A.SW, A.TS, A.TT
cov = np.nonzero(np.isfinite(S.interp(TS, TT, SW.t)[:, 0, 0]) & np.isfinite(S.interp(TS, TT, SW.t + 0.11)[:, 0, 0]))[0]; cov = cov[len(cov)//2: len(cov)//2 + 60]
kept, R = M.build(out, cov, set(cov.tolist()), M.V5); P = np.concatenate([r["p"] for r in R]); O = np.concatenate([r["o"] for r in R]); n = np.concatenate([r["n"] for r in R])
tracked, Lo, *_ = C.carve(out, cov)
k10 = A.pack(np.floor(P / M.V5).astype(np.int64) // 2); i = np.searchsorted(tracked, k10); keep = Lo[i] > 0
N = np.asarray(M.normals(P, O).normals); v = (O - P) / np.linalg.norm(O - P, axis=1)[:, None]
inc = np.degrees(np.arccos(np.clip(np.abs(np.einsum("ij,ij->i", N, v)), 0, 1)))
G = xyz(read_pcd(S.tls_path("kb04"))).astype(np.float64); good = cKDTree(G).query(P, distance_upper_bound=0.05, workers=-1)[0] < 0.05; del G
rm = ~keep; r = dict(points=len(P), removed=int(rm.sum()), removed_good=int((rm & good).sum()), removed_bad=int((rm & ~good).sum()),
    kept_good=int((keep & good).sum()), kept_bad=int((keep & ~good).sum()),
    median_inc_removed_good=float(np.median(inc[rm & good])), median_inc_kept_good=float(np.median(inc[keep & good])),
    median_inc_removed_bad=float(np.median(inc[rm & ~good])))
for lo, hi in ((0, 45), (45, 60), (60, 75), (75, 90.1)):
    m = (inc >= lo) & (inc < hi); r[f"removal_share_{lo}_{int(hi)}"] = float(rm[m].mean()); r[f"points_{lo}_{int(hi)}"] = int(m.sum())
    r[f"removed_good_share_{lo}_{int(hi)}"] = float((rm & good)[m].sum() / max(good[m].sum(), 1))
r["a_median_above_70"] = r["median_inc_removed_good"] > 70; r["b_ratio_2x"] = r["removal_share_75_90"] >= 2 * r["removal_share_0_45"]
Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True); Path(sys.argv[1]).write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
