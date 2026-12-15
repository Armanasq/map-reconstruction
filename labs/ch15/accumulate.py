"""Chapter 15 lab: the accumulated point-cloud map of Keble College 04 from every sweep with a pose, scored against the
survey, and where it disagrees.

    python -m labs.ch15.accumulate OUT_DIR [--smoke]

Map: every sweep the reference trajectory covers, returns 1-60 m, identical dual-return copies removed, each return
placed with the pose at its own time (Chapter 14's decision). Points are bucketed into 25 m ground tiles on disk, and
each tile is reduced to 1 cm voxels (mean position, return count) with the same grid origin everywhere. For 10 cm voxels
the lab also keeps how many distinct sweeps put a return there and the first and last of them. The map is cropped to the
survey's box, as in Chapter 12.
Scores: precision at 5 cm against the whole survey, recall at 5 cm against the survey within 15 m of the path.
Statistical outlier removal (15.3): Open3D, 20 neighbours, 2 standard deviations, per tile with a 1 m margin; its effect
on precision and recall with the paired block bootstrap of Chapter 13 (10 m squares).
Disagreement (15.4): map points more than 20 cm from the survey, gathered in 10 cm voxels and joined into connected
groups (voxels touching by a face, edge or corner). For each of the largest groups: size, height relative to the
median height of the sensor path (the key height_above_ground_m is named for that reference, not the ground), number of sweeps that saw it and over how long. The five largest are projected into the camera image taken in
the middle of their observation, and the crops, with the projected centroid circled, are saved for inspection.

Checks, written before running:
 D1 (Chapter 11's count) over all 6,828 sweeps, the identical copies flagged by dual_duplicate_mask number
    round(0.9571740982758995 x 198,354,796) = 189,860,073 (results/ch11), to within 0.001 %. Two codes, one definition
 A1 (accounting) the returns written to tiles equal the returns read after the range and duplicate filters, and the
    return counts of the 1 cm voxels add up to them
 S1 (known answer, synthetic) on a 10 x 10 m plane sampled every 1 cm with 2 mm noise plus 1 % of points scattered
    0.3-1 m off it, the outlier filter removes at least 95 % of the scattered points and at most 1 % of the plane's
Writes accumulate.json, crops/*.png and map_far.npz. SMOKE (--smoke): 60 consecutive covered sweeps for the map (D1 over
100 sweeps, compared with nothing), 200 resamples.
"""
import io, json, shutil, sys, zipfile
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.camera import Fisheye
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord
from labs.ch13.floor import blocks, boot
from labs.ch14.deskew import world

TILE, V1, V10, TAU, FAR = 25.0, 0.01, 0.10, 0.05, 0.20
IDENTICAL_CH11 = int(round(0.9571740982758995 * 198_354_796))
OUT = None


def init(out=None):
    global SW, TS, TT, OUT
    SW = S.Sweeps("kb04"); TS, TT = S.tum(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    if out is not None:
        OUT = Path(out)


def pack(k):
    k = k + (1 << 20); return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def unpack(key):
    return np.stack([(key >> 42) & 0x1FFFFF, (key >> 21) & 0x1FFFFF, key & 0x1FFFFF], 1) - (1 << 20)


def bucket(job):
    cid, idx, covered = job; dups = 0; kept = 0; parts = {}
    for i in idx:
        a = SW[i]; dup = S.dual_duplicate_mask(a); dups += int(dup.sum())
        if i not in covered:
            continue
        a = a[~dup]; p = xyz(a).astype(np.float64); r = np.linalg.norm(p, axis=1); k = np.isfinite(r) & (r >= 1) & (r <= 60)
        w = world(p[k], a["timestamp"][k].astype(np.float64), TS, TT, "point"); ok = np.isfinite(w[:, 0]); w = w[ok]; kept += len(w)
        tk = np.floor(w[:, :2] / TILE).astype(np.int64)
        for key in np.unique(tk, axis=0):
            m = np.all(tk == key, 1); parts.setdefault(tuple(key), []).append(np.c_[w[m].astype(np.float32), np.full(m.sum(), i, np.float32)])
    for key, v in parts.items():
        d = OUT / "tiles" / f"{key[0]}_{key[1]}"; d.mkdir(parents=True, exist_ok=True); np.save(d / f"{cid}.npy", np.concatenate(v))
    return dups, kept


def voxelize(tile):
    X = np.concatenate([np.load(f) for f in sorted(tile.glob("*.npy"))]); w = X[:, :3].astype(np.float64); s = X[:, 3].astype(np.int64)
    k1 = np.floor(w / V1).astype(np.int64)                         # 10 cm cells are exact unions of 1 cm cells
    key, inv, cnt = np.unique(pack(k1), return_inverse=True, return_counts=True)
    m = np.stack([np.bincount(inv, w[:, j]) for j in range(3)], 1) / cnt[:, None]
    k10 = pack(k1 // 10); pair = np.unique(np.c_[k10, s], axis=0)
    u10, first = np.unique(pair[:, 0], return_index=True); nsw = np.diff(np.r_[first, len(pair)])
    lo = np.minimum.reduceat(pair[:, 1], first); hi = np.maximum.reduceat(pair[:, 1], first)
    j = np.searchsorted(u10, pack(unpack(key) // 10)); assert np.array_equal(u10[j], pack(unpack(key) // 10))
    return dict(p=m, n=cnt, nsw=nsw[j], first=lo[j], last=hi[j], returns=len(w))


def sor(job):
    import open3d as o3d
    core, ctx = job                               # core: indices of the tile's points; ctx: tile + 1 m margin
    pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(MAP[ctx])
    _, keep = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    flag = np.zeros(len(ctx), bool); flag[np.asarray(keep, int)] = True
    pos = np.searchsorted(ctx, core); return core, flag[pos]


def s1():
    import open3d as o3d
    rng = np.random.default_rng(15); g = np.arange(0, 10, 0.01)
    P = np.c_[np.repeat(g, len(g)), np.tile(g, len(g)), rng.normal(0, 0.002, len(g) ** 2)]
    n = len(P) // 100; O = np.c_[rng.uniform(0, 10, (n, 2)), rng.choice([-1, 1], n) * rng.uniform(0.3, 1.0, n)]
    pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(np.r_[P, O])
    _, keep = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0); k = np.zeros(len(P) + n, bool); k[np.asarray(keep, int)] = True
    res = dict(outliers_removed=float(1 - k[len(P):].mean()), plane_removed=float(1 - k[:len(P)].mean()))
    res["PASS"] = bool(res["outliers_removed"] >= 0.95 and res["plane_removed"] <= 0.01); return res


def crops(groups, out, ground):
    from PIL import Image
    seq = S.seq_dir("kb04"); z = zipfile.ZipFile(seq / "raw/images.zip"); names = sorted(n for n in z.namelist() if n.endswith(".jpg"))
    cams = [Fisheye.from_yaml(S.ROOT / f"calibration/cam{c}.yaml") for c in range(3)]
    tim = {c: np.array([float(Path(n).stem) for n in names if n.startswith(f"cam{c}/")]) for c in range(3)}
    nm = {c: [n for n in names if n.startswith(f"cam{c}/")] for c in range(3)}
    out.mkdir(parents=True, exist_ok=True); info = []
    for g in groups:
        tm = float(SW.t[int(g["mid_sweep"])]); best = None
        for c in range(3):
            j = int(np.argmin(np.abs(tim[c] - tm))); ti = tim[c][j]
            Tc = S.T_CAM_LIDAR[c] @ np.linalg.inv(S.T_BASE_LIDAR) @ np.linalg.inv(S.interp(TS, TT, [ti])[0])
            q = Tc[:3, :3] @ np.array(g["centroid"]) + Tc[:3, 3]
            if q[2] <= 0.3:
                continue
            uv = cams[c].project(q[None])[0]; d = np.hypot(uv[0] - cams[c].w / 2, uv[1] - cams[c].h / 2)
            if 0 <= uv[0] < cams[c].w and 0 <= uv[1] < cams[c].h and (best is None or d < best[0]):
                best = (d, c, j, uv, float(q[2]))
        if best is None:
            info.append(dict(group=g["rank"], camera=None)); continue
        _, c, j, uv, depth = best; im = Image.open(io.BytesIO(z.read(nm[c][j]))).convert("RGB")
        h = int(np.clip(1.2 * 600 / depth * max(g["extent_m"][:2]) + 80, 120, 500))
        box = (int(uv[0] - h), int(uv[1] - h), int(uv[0] + h), int(uv[1] + h))
        crop = im.crop(box).resize((360, 360)); f = out / f"group{g['rank']}.png"
        from PIL import ImageDraw
        dr = ImageDraw.Draw(crop); dr.ellipse((168, 168, 192, 192), outline=(255, 210, 0), width=3); crop.save(f)   # projected centroid
        info.append(dict(group=g["rank"], camera=c, image=Path(nm[c][j]).name, uv=[float(uv[0]), float(uv[1])], depth_m=depth, file=f.name))
    return info


def main(out, smoke):
    global MAP
    out = Path(out) / ("smoke" if smoke else "full"); init(out); nb = 200 if smoke else 2000
    cov = np.nonzero(np.isfinite(S.interp(TS, TT, SW.t)[:, 0, 0]) & np.isfinite(S.interp(TS, TT, SW.t + 0.11)[:, 0, 0]))[0]
    if smoke:
        cov = cov[len(cov) // 2: len(cov) // 2 + 60]; idx = np.arange(cov[0], cov[0] + 100)
    else:
        idx = np.arange(len(SW))
    covered = set(cov.tolist())
    with RunRecord(out, dict(smoke=smoke, sweeps_map=len(cov), sweeps_d1=len(idx), tile_m=TILE, voxel_m=V1, far_m=FAR, resamples=nb),
                   [S.tls_path("kb04"), S.seq_dir("kb04") / "raw/lidar-clouds.zip"]) as rec:
        res = dict(S1=s1())
        shutil.rmtree(out / "tiles", ignore_errors=True)
        jobs = [(k, c.tolist(), covered) for k, c in enumerate(np.array_split(idx, max(len(idx) // 40, 1)))]
        with Pool(16, initializer=init, initargs=(out,)) as pool:
            B = pool.map(bucket, jobs, chunksize=1)
        dups, kept = sum(b[0] for b in B), sum(b[1] for b in B)
        res["D1"] = dict(sweeps=len(idx), flagged=dups, chapter11=IDENTICAL_CH11, relative=dups / IDENTICAL_CH11 - 1)
        res["D1"]["PASS"] = bool(smoke or abs(res["D1"]["relative"]) <= 1e-5)
        with Pool(6, initializer=init, initargs=(out,)) as pool:
            Vx = pool.map(voxelize, sorted((out / "tiles").iterdir()), chunksize=1)
        shutil.rmtree(out / "tiles")
        M = np.concatenate([v["p"] for v in Vx]); n = np.concatenate([v["n"] for v in Vx]); nsw = np.concatenate([v["nsw"] for v in Vx])
        first = np.concatenate([v["first"] for v in Vx]); last = np.concatenate([v["last"] for v in Vx])
        res["A1"] = dict(returns_read=kept, returns_in_tiles=sum(v["returns"] for v in Vx), returns_in_voxels=int(n.sum()))
        res["A1"]["PASS"] = bool(kept == res["A1"]["returns_in_tiles"] == res["A1"]["returns_in_voxels"])
        G = xyz(read_pcd(S.tls_path("kb04"))).astype(np.float64)
        box = np.all((M >= G.min(0)) & (M <= G.max(0)), 1); M, n, nsw, first, last = M[box], n[box], nsw[box], first[box], last[box]
        path = S.interp(TS, TT, np.arange(TS[0], TS[-1], 0.5))[:, :3, 3]; path = path[np.isfinite(path[:, 0])]
        Gn = G[cKDTree(path).query(G, distance_upper_bound=15, workers=-1)[0] < 15]
        d = cKDTree(G).query(M, workers=-1)[0]; tm = cKDTree(M); dr = tm.query(Gn, workers=-1)[0]
        res["map"] = dict(points=len(M), returns=int(n.sum()), outside_survey_box=int((~box).sum()), survey_points_near=len(Gn),
                          accuracy_m=float(d.mean()), median_m=float(np.median(d)), precision=float((d < TAU).mean()), recall=float((dr < TAU).mean()),
                          precision_by_threshold={str(t): float((d < t).mean()) for t in (0.03, 0.05, 0.1, 0.2)},
                          recall_by_threshold={str(t): float((dr < t).mean()) for t in (0.03, 0.05, 0.1, 0.2)})
        # outlier removal, per tile with a 1 m margin
        MAP = M; tk = np.floor(M[:, :2] / TILE).astype(np.int64); keys = np.unique(tk, axis=0); sj = []
        for key in keys:
            core = np.nonzero(np.all(tk == key, 1))[0]
            lo, hi = key * TILE - 1.0, (key + 1) * TILE + 1.0
            ctx = np.nonzero(np.all((M[:, :2] >= lo) & (M[:, :2] < hi), 1))[0]; sj.append((core, ctx))
        with Pool(8) as pool:
            K = pool.map(sor, sj, chunksize=1)
        keep = np.zeros(len(M), bool)
        for core, f in K:
            keep[core] = f
        dk = cKDTree(M[keep]).query(Gn, workers=-1)[0]
        kb = blocks(M, 10, Gn[:, :2].min(0)); kg = blocks(Gn, 10, Gn[:, :2].min(0))
        pa, pb = boot([kb, kb[keep]], [d < TAU, (d < TAU)[keep]], nb, np.random.default_rng(15))
        ra, rb = boot([kg, kg], [dr < TAU, dk < TAU], nb, np.random.default_rng(15))
        res["SOR"] = dict(removed=int((~keep).sum()), removed_share=float((~keep).mean()), precision=float((d[keep] < TAU).mean()), recall=float((dk < TAU).mean()),
                          precision_change=float((d[keep] < TAU).mean() - (d < TAU).mean()), precision_change_se=float((pb - pa).std()),
                          recall_change=float((dk < TAU).mean() - (dr < TAU).mean()), recall_change_se=float((rb - ra).std()),
                          removed_far_share=float((d[~keep] > FAR).mean()) if (~keep).any() else float("nan"), far_share_all=float((d > FAR).mean()))
        # disagreement: groups of far points
        ground = float(np.median(path[:, 2]))
        far = d > FAR; kf = pack(np.floor(M[far] / V10).astype(np.int64)); u, inv = np.unique(kf, return_inverse=True)
        cen = (unpack(u) + 0.5) * V10; pr = cKDTree(cen).query_pairs(V10 * np.sqrt(3) + 1e-6, output_type="ndarray")
        nc, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(u), len(u))), directed=False)
        pl = lab[inv]; sizes = np.bincount(lab, minlength=nc); order = np.argsort(-sizes)
        Mf, nswf, ff, lf = M[far], nsw[far], first[far], last[far]
        span = (SW.t[lf] - SW.t[ff]); groups = []
        for rank, g in enumerate(order[:20]):
            m = pl == g; lo, hi = Mf[m].min(0), Mf[m].max(0)
            groups.append(dict(rank=rank + 1, voxels=int(sizes[g]), points=int(m.sum()), centroid=Mf[m].mean(0).tolist(), extent_m=(hi - lo).tolist(),
                               height_above_ground_m=[float(lo[2] - ground), float(hi[2] - ground)], sweeps_median=float(np.median(nswf[m])),
                               time_span_s=float(span[m].max()), first_s=float(SW.t[ff[m].min()] - TS[0]), last_s=float(SW.t[lf[m].max()] - TS[0]),
                               mid_sweep=int(np.median(np.r_[ff[m], lf[m]]))))
        transient = nswf <= 10
        res["far"] = dict(points=int(far.sum()), share=float(far.mean()), voxels=len(u), groups=int(nc), share_in_top20=float(np.isin(pl, order[:20]).mean()),
                          share_seen_by_at_most_10_sweeps=float(transient.mean()), groups_top=groups)
        shutil.rmtree(out / "crops", ignore_errors=True); res["crops"] = crops(groups[:5], out / "crops", ground)
        np.savez_compressed(out / "map_far.npz", p=Mf.astype(np.float32), group=pl.astype(np.int32), nsw=nswf.astype(np.int32))
        res["PASS"] = bool(res["S1"]["PASS"] and res["D1"]["PASS"] and res["A1"]["PASS"]); rec.extra["PASS"] = res["PASS"]
        (out / "accumulate.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("far",)}, indent=1)); print(json.dumps({k: v for k, v in res["far"].items() if k != "groups_top"}))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
