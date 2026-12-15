"""Diagnostic for the Chapter 12 smoke failure of G1 (precision after a shift, predicted from the local plane).

    python -m labs.ch12.diag_g1 OUT_DIR

Hypothesis: the plane model only overstates distances, because a shifted point may find a nearer survey point on
another surface (an edge, a corner, a second wall), which the model of one plane cannot see. If so, the shortfall
is concentrated in points whose nearest survey point after the shift is far from the one before (it switched surface)
and in points whose survey neighbourhood is not planar. Same map as the smoke run (30 sweeps), 100,000 sample points,
shift 10 cm along x. Writes diag_g1.json.
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz
from labs.ch12.evaluate import sweeps


def main(out):
    import open3d as o3d
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ts, T = S.tum(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); sw = S.Sweeps("kb04")
    cov = np.nonzero(np.isfinite(S.interp(ts, T, sw.t)[:, 0, 0]) & np.isfinite(S.interp(ts, T, sw.t + 0.1)[:, 0, 0]))[0]
    idx = cov[len(cov) // 2: len(cov) // 2 + 30]
    with Pool(16) as pool:
        M = np.concatenate(pool.map(sweeps, [c.tolist() for c in np.array_split(idx, 64) if len(c)]))
    G = xyz(read_pcd(S.tls_path("kb04"))); pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(M)
    X = np.asarray(pc.crop(o3d.geometry.AxisAlignedBoundingBox(G.min(0), G.max(0))).voxel_down_sample(voxel_size=0.01).points)
    s = X[np.random.default_rng(12).choice(len(X), 100_000, replace=False)]
    tree = cKDTree(G); d0, j = tree.query(s, workers=-1); _, nb = tree.query(G[j], k=20, workers=-1)
    P = G[nb] - G[nb].mean(1, keepdims=True); w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", P, P)); n = v[:, :, 0]
    flat = w[:, 0] / w.sum(1)                                            # 0 for a perfect plane
    sg = np.einsum("ni,ni->n", n, s - G[j]); g2 = np.maximum(d0 ** 2 - sg ** 2, 0); d = 0.10
    dm, jm = tree.query(s + [d, 0, 0], workers=-1); dp = np.sqrt((sg + d * n[:, 0]) ** 2 + g2)
    moved = np.linalg.norm(G[jm] - G[j], axis=1)                         # how far the nearest survey point moved
    groups = dict(all=np.ones(len(s), bool), planar=flat < 0.01, not_planar=flat >= 0.01,
                  same_patch=moved <= 0.15, switched=moved > 0.15, planar_and_same=(flat < 0.01) & (moved <= 0.15))
    res = dict(shift_m=d, measured_never_above_predicted=float((dm <= dp + 1e-9).mean()))
    for k, m in groups.items():
        res[k] = dict(share=float(m.mean()), precision_measured=float((dm[m] < 0.05).mean()), precision_pred=float((dp[m] < 0.05).mean()),
                      contribution_to_gap=float(((dm < 0.05) & ~(dp < 0.05) & m).sum() - ((dp < 0.05) & ~(dm < 0.05) & m).sum()) / len(s))
    (out / "diag_g1.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
