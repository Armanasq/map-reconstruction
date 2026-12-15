"""Chapter 18 lab: truncated signed distance fusion of every return of Keble College 04, against the 5 cm voxel means.

    python -m labs.ch18.fusion OUT_DIR [--smoke]

Input (18.1): the returns of Chapter 16, every covered sweep, 1-60 m, identical dual-return copies removed, each placed
with the pose at its own time, with the sensor's position at that time as its origin.
Fusion (18.2-18.4): 5 cm voxels, truncation 15 cm (three voxels). For each return the voxels a segment from 15 cm
before to 15 cm beyond its end point crosses (the traversal of Chapter 17, after Amanatides and Woo, 1987) receive a
signed distance d, positive in front of the surface. Two distances, both evaluated at the voxel centre c:
  euclid  the distance from c to the end point p, signed by the side of p that c is on along the ray, as VDBFusion
          computes it (ComputeSDF in VDBVolume.cpp)
  proj    the projective distance along the ray, |p - o| - (c - o) . u, as in KinectFusion and Chapter 1
As in VDBFusion, a voxel with d <= -15 cm is not updated and d is clipped at +15 cm. Weight 1 per update, so each
voxel holds the mean of its updates (the running average of Curless and Levoy, 1996, Eq. 3-4, with w = 1). No
space carving (18.5): voxels nearer the sensor than 15 cm before the end point are not touched.
Mesh (18.6): marching cubes (scikit-image) on blocks of 20 x 20 x 20 voxels with a one-voxel overlap, keeping a face
only where both voxels of every edge it crosses were updated (labs.ch01.facade.mesh_from).
Tiles: Chapter 16's 25 m squares, each fused with the returns of its neighbours whose end points lie within 0.4 m of
it, so that voxels at its edges and the overlap layer receive every update they would receive in one piece.
Control: Chapter 16's 5 cm voxel means of the same returns. Scoring: Chapter 16's score() (meshes sampled one point
per 4 cm2, precision and recall at 5 cm, recall within 15 m of the path, paired block bootstrap over 10 m squares).
Minimum detectable effects from the answerability check written before this lab: about 0.03 in precision and 0.008
in recall for a fusion against the control, 0.024 in precision between the two distances; each is restated from the
run's own standard errors (2.8 se).

Checks, written before running:
 T1 (known answer, analytic) the sphere of Chapter 2 (R = 1 m, twelve sensor positions 4 m away, 40,000 exact rays
    each) fused at 5 cm by each distance: median |radial error| of the mesh vertices <= v/10 = 5 mm
 T2 (known answer, 18.4) a plane at z = 0.013 m seen from 3 m above with Gaussian range noise of 1 cm, about 100
    returns per 5 cm column: median |z - 0.013| of the mesh vertices <= 2 mm by each distance (the mean of n samples
    has a standard error of sigma / sqrt(n), 1 mm)
 T3 (consistency of the tiling) the plane of T2 fused in 2 m tiles with the halo gives the same voxel values as in one
    piece (largest difference <= 1e-9 m) and the same number of triangles
 A1 (accounting) returns read = returns in the control = returns that updated at least one voxel, 202,706,152 on the
    full run
 R1 (reproduction) the control's precision and recall equal Chapter 16's records to 1e-12:
    0.8142307197134219/0.14498961790222106 (smoke), 0.5530766597037103/0.9045213339157371 (full)
History. Run alone before the first smoke run, T1 passed (median radial error 2.4 mm euclid, 2.7 mm proj) and T2 and
T3 failed. T3: range noise moves 1,182 of the 640,000 end points just outside the 4 m square, into nine further 2 m
tiles that the tiled run meshed and the one-piece reference did not. The comparison now covers the square's four
tiles, with every other return still used as halo; the criterion is unchanged. T2 failed for euclid only, 2.11 mm
against 2 mm (proj 0.68 mm). Cause test: without noise the error is the same, -2.7 mm (proj -0.42 mm), on the same
rays, traversal and meshing, so it is the distance rule. Off the ray, the straight-line distance to one end point is
larger than the distance to the surface, and the surface is pulled behind its true position. T2 stays failed for
euclid. It is a property of the distance VDBFusion uses, not a defect of this code.
SMOKE (--smoke): the 60 sweeps of Chapter 16's smoke run, 200 resamples. Writes fusion.json.
"""
import json, resource, shutil, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from recon3d import spires as S
from recon3d.runrec import RunRecord
import labs.ch15.accumulate as A
import labs.ch16.surfaces as M
from labs.ch17.carve import ray_keys
from labs.ch01.facade import mesh_from

V, TRUNC, BLOCK, HALO = 0.05, 0.15, 20, 0.4
KINDS = ("euclid", "proj")
WORKERS = 3
REF = {True: (0.8142307197134219, 0.14498961790222106), False: (0.5530766597037103, 0.9045213339157371)}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- fusion
def updates(o, p, kind, v=V, trunc=TRUNC):
    """Voxel keys (n, 3), signed distances and ray index of every update the returns (o -> p) make."""
    o = np.asarray(o, np.float64); p = np.asarray(p, np.float64)
    rho = np.linalg.norm(p - o, axis=1); u = (p - o) / rho[:, None]
    a, b = p - trunc * u, p + trunc * u
    k, r = ray_keys(a, b, v)                                    # the cells entered before b's cell, a's cell included
    kb = np.floor(b / v).astype(np.int64); same = np.all(np.floor(a / v).astype(np.int64) == kb, 1)
    k = np.r_[k, kb]; r = np.r_[r, np.arange(len(p))]          # b's cell for every ray (a and b never share a cell here)
    if same.any():
        raise ValueError("segment inside one cell")
    c = (k + 0.5) * v
    if kind == "euclid":
        d = np.linalg.norm(p[r] - c, axis=1) * np.sign(np.einsum("ij,ij->i", c - o[r], p[r] - c))
    else:
        d = rho[r] - np.einsum("ij,ij->i", c - o[r], u[r])
    keep = d > -trunc
    return k[keep], np.minimum(d[keep], trunc), r[keep]


def accumulate(parts):
    """Merge (packed keys, sum of d, count) parts into one sorted set."""
    k = np.concatenate([x[0] for x in parts]); s = np.concatenate([x[1] for x in parts]); n = np.concatenate([x[2] for x in parts])
    u, inv = np.unique(k, return_inverse=True)
    return u, np.bincount(inv, s, len(u)), np.bincount(inv, n, len(u)).astype(np.int64)


def fuse(O, P, kind, lo_k=None, hi_k=None, n_own=None, chunk=500_000):
    """Mean signed distance and update count per voxel, for voxels whose x, y keys lie in [lo_k, hi_k) if given.
    Returns (packed keys, mean d, count, number of the first n_own returns that updated at least one voxel)."""
    n_own = len(P) if n_own is None else n_own
    parts, touched = [], 0
    for c0 in range(0, len(P), chunk):
        k, d, r = updates(O[c0:c0 + chunk], P[c0:c0 + chunk], kind)
        if lo_k is not None:
            m = np.all((k[:, :2] >= lo_k) & (k[:, :2] < hi_k), 1); k, d, r = k[m], d[m], r[m]
        touched += len(np.unique(r[r + c0 < n_own])); parts.append(accumulate([(A.pack(k), d, np.ones(len(d), np.int64))]))
        if len(parts) > 8:
            parts = [accumulate(parts)]
    if not parts:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0, np.int64), 0
    key, s, n = accumulate(parts)
    return key, s / n, n, touched


def mesh(key, D, W, lo_k, hi_k, v=V, trunc=TRUNC):
    """Marching cubes over the blocks whose lowest voxel lies in [lo_k, hi_k) in x and y. Each block is a dense
    (BLOCK + 1)^3 array; the extra layer comes from the next block, so every cube is meshed exactly once."""
    if len(key) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    k = A.unpack(key); B = BLOCK; Vs, Fs, nv = [], [], 0
    blk, loc = np.floor_divide(k, B), np.mod(k, B)
    bl, ll, sl = [blk], [loc], [np.arange(len(k))]              # a voxel at local index 0 is also index B of the block before
    for ax in range(1, 8):
        sh = np.array([(ax >> i) & 1 for i in range(3)]); m = np.all((loc == 0) | (sh == 0), 1)
        bl.append(blk[m] - sh); ll.append(loc[m] + sh * B); sl.append(np.nonzero(m)[0])
    bk, lc, src = np.concatenate(bl), np.concatenate(ll), np.concatenate(sl)
    own = np.all((bk[:, :2] * B >= lo_k) & (bk[:, :2] * B < hi_k), 1); bk, lc, src = bk[own], lc[own], src[own]
    pb = A.pack(bk); o = np.argsort(pb, kind="stable"); pb, lc, src = pb[o], lc[o], src[o]
    cut = np.r_[0, np.nonzero(np.diff(pb))[0] + 1, len(pb)]
    for c0, c1 in zip(cut[:-1], cut[1:]):
        Dd = np.full((B + 1,) * 3, trunc); Wd = np.zeros((B + 1,) * 3)
        ix = tuple(lc[c0:c1].T); Dd[ix] = D[src[c0:c1]]; Wd[ix] = W[src[c0:c1]]
        if not ((Dd < 0) & (Wd > 0)).any() or not ((Dd > 0) & (Wd > 0)).any():
            continue
        vs, fs = mesh_from(Dd, Wd, lo=A.unpack(pb[c0:c0 + 1])[0] * B * v, v=v)
        if len(fs):
            Vs.append(vs.astype(np.float64)); Fs.append(fs.astype(np.int64) + nv); nv += len(vs)
    if not Vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.concatenate(Vs), np.concatenate(Fs)


def fuse_tile(X, H, lo_k, hi_k, kind):
    """One tile: its own returns X and halo returns H (rows x, y, z, ox, oy, oz). Voxels of the tile and a one-voxel
    margin are fused; the mesh covers the tile's own blocks."""
    Y = np.concatenate([X, H]) if len(H) else X
    key, D, W, touched = fuse(Y[:, 3:], Y[:, :3], kind, lo_k - 1, hi_k + 1, n_own=len(X))
    Vt, Ft = mesh(key, D, W, lo_k, hi_k)
    return key, D, W, Vt, Ft, touched


# ---------------------------------------------------------------- tiles
def tile_job(job):
    """Control and both fusions of one tile; samples written to disk, statistics returned."""
    tdir, nbr, seed = job; t0 = time.time()
    X = np.concatenate([np.load(f) for f in sorted(tdir.glob("*.npy"))]).astype(np.float64)
    key2 = tuple(int(x) for x in tdir.name.split("_")); lo = np.array(key2) * M.TILE; hi = lo + M.TILE
    H = []
    for nd in nbr:
        Y = np.concatenate([np.load(f) for f in sorted(nd.glob("*.npy"))]).astype(np.float64)
        H.append(Y[np.all((Y[:, :2] >= lo - HALO) & (Y[:, :2] < hi + HALO), 1)])
    H = np.concatenate(H) if H else np.zeros((0, 6))
    out = tdir.parent.parent / "samples"; rng = np.random.default_rng(seed)
    r = M.reduce_tile((tdir, M.V5)); np.save(out / f"{key2[0]}_{key2[1]}_points.npy", r["p"].astype(np.float32))
    st = dict(tile=key2, returns=len(X), halo=len(H), control_returns=int(r["n"].sum()))
    lo_k, hi_k = np.round(lo / V).astype(np.int64), np.round(hi / V).astype(np.int64)
    for kind in KINDS:
        key, D, W, Vt, Ft, touched = fuse_tile(X, H, lo_k, hi_k, kind)
        np.save(out / f"{key2[0]}_{key2[1]}_{kind}.npy", M.sample(Vt, Ft, rng).astype(np.float32))
        st[kind] = dict(touched=int(touched), voxels=int(np.all((A.unpack(key)[:, :2] >= lo_k) & (A.unpack(key)[:, :2] < hi_k), 1).sum()),
                        triangles=int(len(Ft)))
    st["seconds"] = round(time.time() - t0, 1); st["peak_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
    return st


def bucket_all(out, idx, covered):
    M.OUT = out; shutil.rmtree(out / "tiles", ignore_errors=True)
    jobs = [(k, c.tolist(), covered) for k, c in enumerate(np.array_split(idx, max(len(idx) // 40, 1)))]
    with Pool(16, initializer=M.init, initargs=(out,)) as pool:
        return sum(pool.map(M.bucket, jobs, chunksize=1))


# ---------------------------------------------------------------- checks
def t1():
    from labs.ch02.sphere import origins, scan, measure
    rng = np.random.default_rng(0); o, p = map(np.concatenate, zip(*(scan(org, 40_000, rng) for org in origins())))
    res = {}
    for kind in KINDS:
        key, D, W, _ = fuse(o, p, kind); k = A.unpack(key)
        Vt, Ft = mesh(key, D, W, k[:, :2].min(0) - BLOCK, k[:, :2].max(0) + BLOCK)
        m = measure(Vt[np.unique(Ft)], V); res[kind] = dict(median_abs_mm=1e3 * m["median_abs_m"], mean_mm=1e3 * m["mean_m"], vertices=m["n_vertices"])
    res["PASS"] = bool(all(res[k]["median_abs_mm"] <= 5 for k in KINDS)); return res


def plane(rng, n=640_000, z0=0.013, sigma=0.01, side=4.0):
    xy = rng.uniform(-side / 2, side / 2, (n, 2)); p = np.c_[xy, np.full(n, z0)]
    o = np.c_[rng.uniform(-side / 2, side / 2, (n, 2)), np.full(n, 3.0)]
    u = (p - o) / np.linalg.norm(p - o, axis=1)[:, None]; return o, p + u * rng.normal(0, sigma, (n, 1))


def t2_t3():
    rng = np.random.default_rng(1); o, p = plane(rng); z0 = 0.013; res = {}
    lo_all, hi_all = np.array([-40, -40]), np.array([40, 40])         # the 2 m tiles -1 and 0 in x and y, in voxels
    for kind in KINDS:
        key, D, W, _ = fuse(o, p, kind); Vt, Ft = mesh(key, D, W, lo_all, hi_all)
        inside = np.all((A.unpack(key)[:, :2] >= lo_all) & (A.unpack(key)[:, :2] < hi_all), 1); key, D = key[inside], D[inside]
        z = Vt[np.unique(Ft), 2]; inner = np.all(np.abs(Vt[np.unique(Ft), :2]) < 1.5, 1)
        res[kind] = dict(median_abs_mm=float(1e3 * np.median(np.abs(z[inner] - z0))), triangles=int(len(Ft)))
        tile = 2.0; X = np.c_[p, o]; tk = np.floor(X[:, :2] / tile).astype(np.int64); keys_t, D_t, n_tri = [], [], 0
        for t in [np.array([i, j]) for i in (-1, 0) for j in (-1, 0)]:      # the square's own tiles; the rest is halo
            lo, hi = t * tile, (t + 1) * tile; own = np.all(tk == t, 1)
            Hm = ~own & np.all((X[:, :2] >= lo - HALO) & (X[:, :2] < hi + HALO), 1)
            lo_k, hi_k = np.round(lo / V).astype(np.int64), np.round(hi / V).astype(np.int64)
            kk, DD, WW, _, FF, _ = fuse_tile(X[own], X[Hm], lo_k, hi_k, kind)
            core = np.all((A.unpack(kk)[:, :2] >= lo_k) & (A.unpack(kk)[:, :2] < hi_k), 1)
            keys_t.append(kk[core]); D_t.append(DD[core]); n_tri += len(FF)
        kt = np.concatenate(keys_t); Dt = np.concatenate(D_t); o_ = np.argsort(kt); kt, Dt = kt[o_], Dt[o_]
        same_keys = bool(np.array_equal(kt, key))
        res[kind].update(tiled_same_voxels=same_keys, tiled_max_diff_m=float(np.abs(Dt - D).max()) if same_keys else None, tiled_triangles=int(n_tri))
    T2 = dict(PASS=bool(all(res[k]["median_abs_mm"] <= 2 for k in KINDS)))
    T3 = dict(PASS=bool(all(res[k]["tiled_same_voxels"] and res[k]["tiled_max_diff_m"] <= 1e-9 and res[k]["tiled_triangles"] == res[k]["triangles"] for k in KINDS)))
    return res, T2, T3


# ---------------------------------------------------------------- run
def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True); M.init(out); nb = 200 if smoke else 2000
    SW, TS, TT = A.SW, A.TS, A.TT
    cov = np.nonzero(np.isfinite(S.interp(TS, TT, SW.t)[:, 0, 0]) & np.isfinite(S.interp(TS, TT, SW.t + 0.11)[:, 0, 0]))[0]
    if smoke:
        cov = cov[len(cov) // 2: len(cov) // 2 + 60]
    with RunRecord(out, dict(smoke=smoke, sweeps=len(cov), voxel_m=V, trunc_m=TRUNC, block=BLOCK, halo_m=HALO, kinds=list(KINDS), resamples=nb),
                   [S.tls_path("kb04"), S.seq_dir("kb04") / "raw/lidar-clouds.zip"]) as rec:
        res = dict(T1=t1()); log("T1", res["T1"])
        d23, res["T2"], res["T3"] = t2_t3(); res["plane"] = d23; log("T2", res["T2"], "T3", res["T3"], d23)
        kept = bucket_all(out, cov, set(cov.tolist())); log("bucketed", kept)
        tiles = sorted((out / "tiles").iterdir()); names = {t.name: t for t in tiles}
        (out / "samples").mkdir(exist_ok=True); jobs = []
        for i, t in enumerate(tiles):
            a, b = (int(x) for x in t.name.split("_"))
            nbr = [names[f"{a + dx}_{b + dy}"] for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy) and f"{a + dx}_{b + dy}" in names]
            jobs.append((t, nbr, 1800 + i))
        jobs.sort(key=lambda j: -sum(f.stat().st_size for f in j[0].glob("*.npy")))
        with Pool(WORKERS, maxtasksperchild=1) as pool:
            T = []
            for st in pool.imap_unordered(tile_job, jobs):
                T.append(st); log("tile", st["tile"], len(T), "/", len(jobs), st["returns"], st["seconds"], "s", st["peak_gb"], "GB")
        shutil.rmtree(out / "tiles")
        T.sort(key=lambda s: s["tile"]); res["tiles"] = T
        n_ret = sum(s["returns"] for s in T); n_ctl = sum(s["control_returns"] for s in T)
        res["A1"] = dict(returns_read=kept, returns_in_tiles=n_ret, returns_in_control=n_ctl, **{f"touched_{k}": sum(s[k]["touched"] for s in T) for k in KINDS})
        res["A1"]["PASS"] = bool(kept == n_ret == n_ctl and all(res["A1"][f"touched_{k}"] == kept for k in KINDS) and (smoke or kept == 202_706_152))
        res["voxels"] = {k: sum(s[k]["voxels"] for s in T) for k in KINDS}; res["triangles"] = {k: sum(s[k]["triangles"] for s in T) for k in KINDS}
        res["peak_gb_max"] = max(s["peak_gb"] for s in T)
        keys = [tuple(s["tile"]) for s in T]; M.METHODS = ("points",) + KINDS; sc = M.score(out, keys, nb, TS, TT)
        s = {m: dict(samples=sc["n_p"][m], precision=sc["hits_p"][m] / sc["n_p"][m], recall=sc["hits_r"][m] / sc["n_r"]) for m in M.METHODS}
        pairs = {}
        for a_, b_ in (("euclid", "points"), ("proj", "points"), ("proj", "euclid")):
            ia, ib = M.METHODS.index(a_), M.METHODS.index(b_); d = {}
            for q, bs in (("precision", sc["bp"]), ("recall", sc["br"])):
                d[q] = s[a_][q] - s[b_][q]; d[q + "_se"] = float((bs[ia] - bs[ib]).std())
                d[q + "_differs"] = bool(abs(d[q]) > 1.96 * d[q + "_se"]); d["mde_" + q] = 2.8 * d[q + "_se"]
            pairs[f"{a_}-{b_}"] = d
        res["scores"], res["pairs"] = s, pairs
        ref = REF[smoke]
        res["R1"] = dict(precision=s["points"]["precision"], recall=s["points"]["recall"], expected=ref,
                         PASS=bool(abs(s["points"]["precision"] - ref[0]) < 1e-12 and abs(s["points"]["recall"] - ref[1]) < 1e-12))
        shutil.rmtree(out / "samples")
        res["PASS"] = bool(all(res[c]["PASS"] for c in ("T1", "T2", "T3", "A1", "R1"))); rec.extra["PASS"] = res["PASS"]
        (out / "fusion.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "tiles"}, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
