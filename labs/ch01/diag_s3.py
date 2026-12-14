"""Cause test for the failed smoke criterion S3 (one-sweep median 2.55 cm at 2-10 m against a 2.5 cm limit).

H_sample: the limit came from 20 sweeps spread over the sequence (2.0 cm), and one sweep's median depends on the surfaces near
the sensor. Test: the same statistic, same code, on 20 spread sweeps, with per-sweep medians. H_ground: the 2-5 m excess is
on near-horizontal ground (grass), where survey and LiDAR disagree by vegetation height. Test: split 2-5 m returns by the
survey's local normal (|n_z| > 0.9 = ground) and greenness of the survey colour (g > r and g > b).
"""
import json, sys
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz
from labs.ch01.build_data import load_tls

sw = S.Sweeps("kb04"); ts, T = S.tum(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
cov = np.isfinite(S.interp(ts, T, sw.t)[:, 0, 0]) & np.isfinite(S.interp(ts, T, sw.t + 0.1)[:, 0, 0])
idx = np.nonzero(cov)[0]; sel = list(idx[np.linspace(0, len(idx) - 1, 20).astype(int)]) + [3443]
D = {i: S.deskew((a := sw[i])[~S.dual_duplicate_mask(a)], ts, T) for i in sel}
allp = np.concatenate([d["p"] for d in D.values()])
tp, tcol, _ = load_tls(allp.min(0) - 1, allp.max(0) + 1); tree = cKDTree(tp)
res = {}
for i, d in D.items():
    e, j = tree.query(d["p"], distance_upper_bound=2.0, workers=-1); m = (d["r"] >= 2) & (d["r"] <= 10)
    res[int(i)] = dict(median_2_10=float(np.median(e[m])), median_2_5=float(np.median(e[m & (d["r"] < 5)])), n=int(m.sum()))
    if i == 3443:
        mm = m & (d["r"] < 5) & np.isfinite(e); q = tp[j[mm]]
        # local normal of the survey around each matched point (PCA of 30 neighbours)
        _, nb = tree.query(q, k=30, workers=-1); X = tp[nb] - tp[nb].mean(1, keepdims=True)
        nz = np.abs(np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))[1][:, :, 0][:, 2])
        c = tcol[j[mm]].astype(int); green = (c[:, 1] > c[:, 0]) & (c[:, 1] > c[:, 2])
        g = nz > 0.9
        res["s3443_split_2_5m"] = {k: dict(share=float(v.mean()), median_cm=float(np.median(e[mm][v]) * 100) if v.any() else None)
                                  for k, v in (("ground_green", g & green), ("ground_other", g & ~green), ("not_ground", ~g))}
pooled = np.concatenate([np.full(1, 0)])  # placeholder to keep structure simple
meds = np.array([res[int(i)]["median_2_10"] for i in sel[:20]])
res["spread20_median_of_medians_cm"] = float(np.median(meds) * 100); res["spread20_range_cm"] = [float(meds.min() * 100), float(meds.max() * 100)]
print(json.dumps(res, indent=1))
