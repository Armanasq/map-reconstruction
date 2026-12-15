"""Chapter 13 lab: the noise floor of the reconstruction metrics on Keble College 04, and the smallest difference
between two maps that the sequence can show.

    python -m labs.ch13.floor OUT_DIR [--smoke]

Two maps of the same data by the same method: A from every 20th covered sweep, B from the sweeps 10 later (1 s apart,
disjoint), each built as in Chapter 12 (identical dual-return copies removed, de-skewed, cropped to the survey's box,
1 cm voxels). Both are scored against the Keble College survey: precision at 5 cm over all map points, recall at
5 cm over the survey points within 15 m of the path. Their difference is noise: the method and the scene are the same.

Uncertainty: the ground plane is cut into square blocks; a paired bootstrap resamples blocks (2,000 times, the same
blocks for A and B) and recomputes each metric as a ratio of sums. Block sides 5, 10 and 20 m are compared, and the
binomial standard error that treats every point as independent is reported beside them. The minimum detectable
effect of a paired comparison, two-sided at 5 % with 80 % power, is (1.96 + 0.84) times the standard error of the
difference.

Check, written before running:
 N1 (calibration) with 10 m blocks, |A - B| is within 1.96 bootstrap standard errors of the difference, for both
    precision and recall. A and B differ only by chance, so a larger difference means the bootstrap underestimates.
Writes floor.json. SMOKE (--smoke): 3 sweeps per map, 200 resamples.
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord
from labs.ch12.evaluate import sweeps

TAU = 0.05


def build(idx, G):
    import open3d as o3d
    with Pool(16) as pool:
        M = np.concatenate(pool.map(sweeps, [c.tolist() for c in np.array_split(idx, 32) if len(c)]))
    pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(M)
    return np.asarray(pc.crop(o3d.geometry.AxisAlignedBoundingBox(G.min(0), G.max(0))).voxel_down_sample(voxel_size=0.01).points)


def blocks(p, side, origin):
    k = np.floor((p[:, :2] - origin) / side).astype(np.int64); return k[:, 0] * 100_000 + k[:, 1]


def boot(keys, hits, n, rng):
    """Paired block bootstrap of hit ratios. keys[j] and hits[j] give each point's block and hit flag in set j; one draw of
    block weights is shared by every set, so differences between sets keep their pairing. Returns one array of n ratios
    per set."""
    u = np.unique(np.concatenate(keys)); idx = [np.searchsorted(u, k) for k in keys]
    W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=n)
    return [W @ np.bincount(i, h.astype(float), len(u)) / (W @ np.bincount(i, None, len(u))) for i, h in zip(idx, hits)]


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); B_ = 200 if smoke else 2000
    ts, T = S.tum(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); sw = S.Sweeps("kb04")
    cov = np.nonzero(np.isfinite(S.interp(ts, T, sw.t)[:, 0, 0]) & np.isfinite(S.interp(ts, T, sw.t + 0.1)[:, 0, 0]))[0]
    iA, iB = cov[0::20], cov[10::20]
    if smoke:
        iA, iB = iA[len(iA) // 2: len(iA) // 2 + 3], iB[len(iB) // 2: len(iB) // 2 + 3]
    with RunRecord(out, dict(sweeps_A=len(iA), sweeps_B=len(iB), tau=TAU, resamples=B_), [S.tls_path("kb04")]) as rec:
        G = xyz(read_pcd(S.tls_path("kb04"))); A, B = build(iA, G), build(iB, G)
        near = cKDTree(S.interp(ts, T, np.arange(ts[0], ts[-1], 0.5))[:, :3, 3]).query(G, distance_upper_bound=15, workers=-1)[0] < 15
        Gn = G[near]; tree = cKDTree(G)
        hitA = tree.query(A, workers=-1)[0] < TAU; hitB = tree.query(B, workers=-1)[0] < TAU
        rA = cKDTree(A).query(Gn, workers=-1)[0] < TAU; rB = cKDTree(B).query(Gn, workers=-1)[0] < TAU
        res = dict(points_A=len(A), points_B=len(B), survey_points_near=len(Gn),
                   A=dict(precision=float(hitA.mean()), recall=float(rA.mean())), B=dict(precision=float(hitB.mean()), recall=float(rB.mean())))
        res["diff"] = dict(precision=res["A"]["precision"] - res["B"]["precision"], recall=res["A"]["recall"] - res["B"]["recall"])
        o = Gn[:, :2].min(0); res["by_block"] = {}
        for side in (5, 10, 20):
            kA, kB, kG = blocks(A, side, o), blocks(B, side, o), blocks(Gn, side, o)
            pa, pb = boot([kA, kB], [hitA, hitB], B_, np.random.default_rng(13))
            ra, rb = boot([kG, kG], [rA, rB], B_, np.random.default_rng(13))
            res["by_block"][str(side)] = dict(blocks=len(np.unique(np.concatenate([kA, kB, kG]))),
                                              se_precision_A=float(pa.std()), se_precision_diff=float((pa - pb).std()),
                                              se_recall_A=float(ra.std()), se_recall_diff=float((ra - rb).std()),
                                              mde_precision=float(2.8 * (pa - pb).std()), mde_recall=float(2.8 * (ra - rb).std()))
        p, r = res["A"]["precision"], res["A"]["recall"]
        res["se_iid"] = dict(precision_A=float(np.sqrt(p * (1 - p) / len(A))), recall_A=float(np.sqrt(r * (1 - r) / len(Gn))),
                             precision_diff=float(np.sqrt(p * (1 - p) / len(A) + p * (1 - p) / len(B))))
        b10 = res["by_block"]["10"]
        res["N1"] = dict(z_precision=float(res["diff"]["precision"] / b10["se_precision_diff"]), z_recall=float(res["diff"]["recall"] / b10["se_recall_diff"]))
        res["N1"]["PASS"] = bool(abs(res["N1"]["z_precision"]) <= 1.96 and abs(res["N1"]["z_recall"]) <= 1.96)
        res["PASS"] = res["N1"]["PASS"]; rec.extra["PASS"] = res["PASS"]
        (out / "floor.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
