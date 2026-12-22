"""Chapter 5: nearest neighbours, outlier filters, point-to-triangle distance and mesh quality, on Keble College 04 data.

    python -m labs.ch05.geometry CH01_RUN LABELS OUT_DIR

CH01_RUN holds tls.npz and fig/facade_mesh.npz (Chapter 1); LABELS is labels.npz from labs.ch05.classify (full run).

Checks, written before running:
 G1 recon3d.geom.point_triangle, minimised over all 173,761 triangles of the façade mesh by brute force, agrees with
    Open3D's RaycastingScene.compute_distance (an independent implementation in single precision) within 1e-5 m for
    2,000 points drawn within 1 m of the mesh's bounding box.
 G2 the façade mesh has 1,838 edge-connected components: union-find over shared edges here, Open3D's
    cluster_connected_triangles in Chapter 2 (exercise 6).
 G3 the k-d tree (SciPy cKDTree) is exact: for 1,000 random survey points perturbed by up to 10 cm, its nearest
    distance equals the brute-force minimum over all survey points, bit for bit.
Reported: mesh quality (boundary and non-manifold edges, triangle aspect ratio, small angles); k-d tree build and query
times against N and the brute-force time per query; the share of each structure class removed by statistical outlier
removal (16 neighbours, mean distance beyond the mean + 2 sd) and by radius outlier removal (fewer than 8 neighbours
within 10 cm).
Added after the first full run, reported with a prediction and no check: the share of each class kept by voxel
downsampling at 10 and 20 cm (first point per voxel). Prediction by counting cells: a surface sampled every 4 cm keeps
about (4 / v)^2 of its points, a line about 4 / v, so planar near 16 % and 4 %, thin near 40 % and 20 %.
Added 22 Dec 2026, the cause of the 3,796 triangles without area (degenerate_triangles): 3,791 have two corners at the same
place, the other five have three on a line, and in 3,794 a corner of the shortest edge is a voxel centre. Chapter 1's tsdf() samples each ray at its end point, so a
voxel that holds only that sample averages to 0, and marching cubes gives each of its edges a vertex at its centre.
Tested on facade.synthetic_check's plane with 20,000 rays: 1,155 such voxels and 2,731 triangles without area; with those
voxels moved to 0.1 mm, none (tests/test_ch05.py). mesh_from(..., allow_degenerate=False) leaves them out.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import geom
from recon3d.runrec import RunRecord


def components(f):
    """Edge-connected components of a triangle list, by union-find over faces sharing an edge."""
    par = np.arange(len(f))
    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    e = np.sort(np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1); fid = np.tile(np.arange(len(f)), 3)
    o = np.lexsort((e[:, 1], e[:, 0])); e, fid = e[o], fid[o]
    same = np.all(e[1:] == e[:-1], 1)
    for a, b in zip(fid[:-1][same], fid[1:][same]):
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb
    roots = np.array([find(i) for i in range(len(f))])
    u, cnt = np.unique(e, axis=0, return_counts=True)
    return len(np.unique(roots)), int((cnt == 1).sum()), int((cnt > 2).sum()), len(u)


def main(ch01, labels, out):
    import open3d as o3d
    ch01, out = Path(ch01), Path(out)
    with RunRecord(out, dict(g1_points=2000, g3_queries=1000, sor=dict(k=16, sd=2.0), ror=dict(r=0.10, min_n=8)),
                   [ch01 / "fig/facade_mesh.npz", ch01 / "tls.npz", labels]) as rec:
        res = {}; rng = np.random.default_rng(0)
        m = np.load(ch01 / "fig/facade_mesh.npz"); v, f = m["verts"].astype(np.float64), m["faces"].astype(np.int64)
        lo, hi = v.min(0) - 1, v.max(0) + 1; q = rng.uniform(lo, hi, (2000, 3))
        A, B, C = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]; t0 = time.time(); d = np.empty(len(q))
        for i, p in enumerate(q):
            cp = geom.point_triangle(np.broadcast_to(p, A.shape), A, B, C); d[i] = np.sqrt(((cp - p) ** 2).sum(1).min())
        res["g1_brute_s"] = time.time() - t0
        sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
        d3 = sc.compute_distance(o3d.core.Tensor(q.astype(np.float32))).numpy()
        G1 = dict(max_abs_diff_m=float(np.abs(d - d3).max()), median_distance_m=float(np.median(d)), PASS=bool(np.abs(d - d3).max() < 1e-5))
        ncomp, nbound, nonman, nedge = components(f)
        G2 = dict(components=ncomp, expected=1838, PASS=ncomp == 1838)
        e1, e2, e3 = np.linalg.norm(B - C, axis=1), np.linalg.norm(C - A, axis=1), np.linalg.norm(A - B, axis=1)
        s = (e1 + e2 + e3) / 2; area = np.sqrt(np.maximum(s * (s - e1) * (s - e2) * (s - e3), 0))
        degen = area <= 1e-12                                                   # reported, kept out of the shape statistics
        e1, e2, e3, s, area = e1[~degen], e2[~degen], e3[~degen], s[~degen], area[~degen]
        R = e1 * e2 * e3 / (4 * area); r = area / s; aspect = R / (2 * r)
        ang = np.degrees(np.arccos(np.clip(np.stack([(e2 ** 2 + e3 ** 2 - e1 ** 2) / (2 * e2 * e3), (e1 ** 2 + e3 ** 2 - e2 ** 2) / (2 * e1 * e3)], 1), -1, 1)))
        amin = np.minimum(ang.min(1), 180 - ang.sum(1))
        res["mesh"] = dict(vertices=int(len(v)), triangles=int(len(f)), degenerate_triangles=int(degen.sum()), edges=nedge, boundary_edges=nbound, nonmanifold_edges=nonman,
                           aspect_p50=float(np.median(aspect)), aspect_p99=float(np.percentile(aspect, 99)), share_min_angle_below_10deg=float((amin < 10).mean()),
                           edge_length_p50_m=float(np.median(np.r_[e1, e2, e3])))
        t = np.load(ch01 / "tls.npz"); x = t["xyz"].astype(np.float64); lab = np.load(labels)["label"]
        t0 = time.time(); tree = cKDTree(x); build = time.time() - t0
        qi = rng.choice(len(x), 1000, replace=False); qq = x[qi] + rng.uniform(-0.1, 0.1, (1000, 3))
        t0 = time.time(); dk, _ = tree.query(qq, workers=1); qt = (time.time() - t0) / 1000
        t0 = time.time(); db = np.empty(100)
        for i in range(100):
            db[i] = np.sqrt(((x - qq[i]) ** 2).sum(1).min())
        bt = (time.time() - t0) / 100
        db_all = np.r_[db, [np.sqrt(((x - qq[i]) ** 2).sum(1).min()) for i in range(100, 1000)]]
        G3 = dict(n=int(len(x)), equal=int((db_all == dk).sum()), PASS=bool((db_all == dk).all()))
        timing = dict(build_s_full=build, query_s_per_point=qt, brute_s_per_point=bt, rows=[])
        for n in (100_000, 1_000_000, 10_000_000):
            s_ = x[rng.choice(len(x), n, replace=False)]; t0 = time.time(); tr = cKDTree(s_); b_ = time.time() - t0
            t0 = time.time(); tr.query(qq, workers=1); timing["rows"].append(dict(n=n, build_s=b_, query_s_per_point=(time.time() - t0) / 1000))
        res["knn"] = timing
        # outlier filters, by structure class (labelled points only)
        dk16, _ = tree.query(x, k=17, workers=-1); md = dk16[:, 1:].mean(1); sor = md > md.mean() + 2 * md.std()
        cnt = tree.query_ball_point(x, 0.10, workers=-1, return_length=True)
        ror = cnt - 1 < 8
        res["filters"] = {geom.NAMES[c]: dict(n=int((lab == c).sum()), sor_removed=float(sor[lab == c].mean()), ror_removed=float(ror[lab == c].mean())) for c in range(1, 5)}
        res["filters"]["all"] = dict(n=int(len(x)), sor_removed=float(sor.mean()), ror_removed=float(ror.mean()))
        res["voxel"] = {}
        for vs in (0.1, 0.2):
            k = np.floor((x - x.min(0)) / vs).astype(np.int64); key = (k[:, 0] * (k[:, 1].max() + 1) + k[:, 1]) * (k[:, 2].max() + 1) + k[:, 2]
            keep = np.zeros(len(x), bool); keep[np.unique(key, return_index=True)[1]] = True
            res["voxel"][f"{vs:g}"] = {geom.NAMES[c]: float(keep[lab == c].mean()) for c in range(1, 5)} | dict(all=float(keep.mean()))
        res.update(G1=G1, G2=G2, G3=G3, PASS=bool(G1["PASS"] and G2["PASS"] and G3["PASS"])); rec.extra["PASS"] = res["PASS"]
        (out / "geometry.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
