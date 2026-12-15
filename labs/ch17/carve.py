"""Chapter 17 lab: carve the accumulated map of Keble College 04 with free space, as OctoMap does, and measure what it
removes and what it costs.

    python -m labs.ch17.carve OUT_DIR CH01_RUN CH05_RUN [--smoke]

Map (the control, 17.4): Chapter 16's 5 cm voxel means of every covered return (labs.ch16.surfaces.build).
Occupancy (17.1, 17.3): the log-odds model of OctoMap (Hornung et al., 2013, Eq. 4 and Eq. 7) with the library's
defaults: hit 0.7 (+0.847), miss 0.4 (-0.405), clamped to [0.1192, 0.971] ([-2.0, 3.5]), occupied above 0.5. Voxels of
10 cm, twice the evaluation tolerance. Every return casts a ray from the sensor's position at its own time (Chapter 14's
per-return pose) to its end point. The voxels a ray crosses are those of OctoMap's computeRayKeys (Amanatides and Woo,
1987): the origin's voxel and every voxel stepped into before the end point's voxel, which is not free. Within one sweep
each voxel is updated once, and a voxel holding an end point of that sweep is updated as occupied only (OctoMap's
computeUpdate: "prefer occupied cells over free ones"). Sweeps are applied in time order, which matters because of the
clamping. Only voxels that hold an end point are tracked: free updates elsewhere cannot change any of them.
Filter: a control point is kept if its 10 cm voxel ends occupied. The survey is read only for scoring.
Scoring (17.4): Chapter 16's score() on the control and the carved map (precision and recall at 5 cm, recall within
15 m of the path, paired block bootstrap over 10 m squares). Recall per class of Chapter 5's survey labels (thin,
vegetated, planar, edge) on the 4 cm survey of Chapter 1 within 15 m of the path, paired in the same way. Minimum
detectable effects from the answerability check written before this lab: precision 0.0034, recall 0.010, thin 0.024;
each is restated from the run's own standard errors (2.8 se).

Checks, written before running:
 K1 (known answer, hand) rays at 10 cm: (0.05,0.05,0.05)->(0.35,0.05,0.05) crosses voxels x = 0, 1, 2 and ends in 3;
    (0.05,0.05,0.05)->(0.25,0.27,0.05) crosses (0,0),(0,1),(1,1),(1,2) and ends in (2,2); a ray inside one voxel crosses
    none. And on 2,000 random rays the crossed voxels equal, for every ray, the voxels that points every 0.05 mm along
    the segment fall in, less the end voxel, and their number is |dkx|+|dky|+|dkz|. The 0.05 mm points turned out to be
    a flawed reference (see History); the voxels are now those with a positive length of the segment inside them, by an
    exact slab test (inside_length), searched among the neighbours of points every 1 cm
 K2 (known answer, hand, Eq. 4) one hit then ten misses: -2.0 (clamped); five hits: 3.5 (clamped); then three misses:
    3.511 - 3 x 0.405 = 2.295 (the library's 0.971 is 3.511, not 3.5)
 K3 (known answer, synthetic) Chapter 16's room, moved off the voxel faces by (3.7, 2.3, 5.1) cm, seen whole from three
    positions in ten sweeps each, plus a cluster of 300 points 0.5 m in front of one wall seen in a first sweep only: carving removes at least 95 % of
    the cluster's points and keeps at least 99 % of the wall points
 A1 (accounting) rays cast = returns read = returns in the control = 202,706,152 on the full run
 A2 (accounting) every control point's 10 cm voxel is a tracked voxel
 R1 (reproduction) the control's precision and recall equal Chapter 16's points: 0.81423/0.14499 (smoke),
    0.55308/0.90450 (full)
 R1b (reproduction, added after R1 failed on the full run) the control's precision and recall equal the values
    Chapter 16's records hold, to 1e-12: 0.8142307197134219/0.14498961790222106 (smoke),
    0.5530766597037103/0.9045213339157371 (full)
History. The unit tests of K1 and K2 failed before any run on real data, both on the expected values written by
hand: the diagonal ray crosses y = 0.1 (at 22.7 % of its length) before x = 0.1 (25 %), so its second voxel is (0,1),
not (1,0), and 3.5 was used for the upper clamp. The expected values were corrected, the code was not changed. K2's tolerance compared the library's clamps with the
rounded 3.5 of the paper; it now compares them with their exact log-odds, -2.000 and 3.511. K1 then failed on 15 of 2,000
random rays: each time the traversal had one voxel more than the 0.05 mm points, with the Manhattan count right. An exact
rational slab test showed that the segment runs 6 to 47 um inside every one of those 15 voxels, between two samples, so
the reference missed them, not the traversal. The reference was replaced by the exact test, with the criterion unchanged.
The first smoke run failed A2: 8 of 706,823 control points had an untracked 10 cm voxel. Cause test: the control is
built from positions stored as float32, the end points were keyed in float64, and all 8 points lie within 1.5 um of a
voxel face (float32 rounding reaches 3.8 um here); with float32 keys none is missing. End points are now rounded to
float32 as the map stores them.
The full run failed R1: recall 0.9045213 against 0.90450, 2.1e-5 off with a tolerance of 1e-5. Cause test: the
reference was typed from a table rounded to four digits (0.9045) and padded with a zero. Chapter 16's record holds
0.9045213339157371 and 0.5530766597037103, and the control's values equal both in every digit. R1 stays failed as
written. R1b compares with the values in the records.
SMOKE (--smoke): the 60 sweeps of Chapter 16's smoke run, 200 resamples. Writes carve.json.
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.runrec import RunRecord
from labs.ch13.floor import blocks, boot
from labs.ch14.deskew import world
from labs.ch16.surfaces import xyz
import labs.ch15.accumulate as A
import labs.ch16.surfaces as M

RES = 0.10
logit = lambda p: float(np.float32(np.log(p / (1 - p))))
LOCC, LFREE, LMIN, LMAX = logit(0.7), logit(0.4), logit(0.1192), logit(0.971)
WORKERS = 8
E = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def ray_keys(O, P, res=RES):
    """Integer voxel keys each ray from O to P crosses, after OctoMap's computeRayKeys. Returns (keys, ray index)."""
    O = np.asarray(O, np.float64); P = np.asarray(P, np.float64)
    ko, ke = np.floor(O / res).astype(np.int64), np.floor(P / res).astype(np.int64)
    d = P - O; length = np.linalg.norm(d, axis=1); act = np.nonzero(np.any(ko != ke, 1))[0]
    out_k, out_r = [ko[act]], [act]
    d = d[act] / length[act, None]; step = np.sign(d).astype(np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        border = (ko[act] + 0.5) * res + step * res * 0.5
        tmax = np.where(step != 0, (border - O[act]) / d, np.inf); tdel = np.where(step != 0, res / np.abs(d), np.inf)
    cur, ke, L, r = ko[act].copy(), ke[act], length[act], act
    while len(r):
        t0, t1, t2 = tmax[:, 0], tmax[:, 1], tmax[:, 2]
        dim = np.where(t0 < t1, np.where(t0 < t2, 0, 2), np.where(t1 < t2, 1, 2)); i = np.arange(len(r))
        cur[i, dim] += step[i, dim]; tmax[i, dim] += tdel[i, dim]
        done = np.all(cur == ke, 1) | (tmax.min(1) > L)
        keep = ~done; out_k.append(cur[keep]); out_r.append(r[keep])
        cur, ke, L, r, tmax, tdel, step = cur[keep], ke[keep], L[keep], r[keep], tmax[keep], tdel[keep], step[keep]
    return np.concatenate(out_k), np.concatenate(out_r)


def update(Lo, free, occ):
    """One sweep's update of tracked log-odds (Eq. 4): free and occ are disjoint index sets, each voxel once."""
    Lo[free] = np.clip(Lo[free] + np.float32(LFREE), LMIN, LMAX); Lo[occ] = np.clip(Lo[occ] + np.float32(LOCC), LMIN, LMAX)


def sweep_update(o, p, tracked):
    """Indices into tracked (sorted packed keys) of the voxels this sweep makes free and occupied."""
    occ = np.unique(A.pack(np.floor(p / RES).astype(np.int64)))
    k, _ = ray_keys(o, p); free = np.setdiff1d(np.unique(A.pack(k)), occ, assume_unique=True)
    i = np.searchsorted(tracked, free); i[i == len(tracked)] = 0; free_i = i[tracked[i] == free]
    occ_i = np.searchsorted(tracked, occ); assert np.all(tracked[np.minimum(occ_i, len(tracked) - 1)] == occ)
    return free_i, occ_i, len(k)


def place(i):
    """World end points and per-return sensor origins of sweep i, filtered as in Chapter 16."""
    a = A.SW[i]; a = a[~S.dual_duplicate_mask(a)]; p = xyz(a).astype(np.float64); r = np.linalg.norm(p, axis=1)
    k = np.isfinite(r) & (r >= 1) & (r <= 60); t = a["timestamp"][k].astype(np.float64)
    w = world(p[k], t, A.TS, A.TT, "point"); o = (S.interp(A.TS, A.TT, t) @ S.T_BASE_LIDAR)[:, :3, 3]
    ok = np.isfinite(w[:, 0]); return w[ok].astype(np.float32).astype(np.float64), o[ok]   # as the map stores them (A2)


def w_init(tracked_path=None):
    global E
    A.init()
    if tracked_path is not None:
        E = np.load(tracked_path, mmap_mode="r")


def w_keys(idx):
    ks = [np.unique(A.pack(np.floor(place(i)[0] / RES).astype(np.int64))) for i in idx]
    return np.unique(np.concatenate(ks)) if ks else np.zeros(0, np.int64)


def w_sweeps(idx):
    out = []
    for i in idx:
        w, o = place(i); f, c, nk = sweep_update(o, w, E); out.append((f.astype(np.int32), c.astype(np.int32), len(w), nk))
    return out


def carve(out, idx):
    """Tracked voxel keys and their final log-odds after every sweep of idx, in time order."""
    chunks = np.array_split(idx, max(len(idx) // 20, 1))
    with Pool(WORKERS, initializer=w_init) as pool:
        tracked = np.unique(np.concatenate(pool.map(w_keys, chunks, chunksize=1)))
    np.save(out / "tracked.npy", tracked); log("tracked voxels", len(tracked))
    Lo = np.zeros(len(tracked), np.float32); n_rays = n_cross = 0
    with Pool(WORKERS, initializer=w_init, initargs=(out / "tracked.npy",)) as pool:
        for c, res in enumerate(pool.imap(w_sweeps, chunks, chunksize=1)):       # imap keeps time order
            for f, o_, nr, nk in res:
                update(Lo, f, o_); n_rays += nr; n_cross += nk
            if c % 50 == 0:
                log("carved chunk", c, "of", len(chunks))
    (out / "tracked.npy").unlink()
    return tracked, Lo, n_rays, n_cross


# ---------------------------------------------------------------- checks
def k1(rng):
    k, r = ray_keys([[0.05] * 3], [[0.35, 0.05, 0.05]]); a = k.tolist() == [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    k, r = ray_keys([[0.05] * 3], [[0.25, 0.27, 0.05]]); b = k.tolist() == [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 2, 0]]
    k, r = ray_keys([[0.01] * 3], [[0.09] * 3]); c = len(k) == 0
    O = rng.uniform(-3, 3, (2000, 3)); P = O + rng.normal(0, 1.5, (2000, 3)); k, r = ray_keys(O, P)
    bad = 0; man = 0
    for j in range(2000):
        got = [tuple(v) for v in k[r == j].tolist()]
        n = int(np.linalg.norm(P[j] - O[j]) / 0.01) + 2; s = O[j] + np.linspace(0, 1, n)[:, None] * (P[j] - O[j])
        nb = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).reshape(3, -1).T
        cand = np.unique((np.floor(s / RES).astype(np.int64)[:, None, :] + nb[None]).reshape(-1, 3), axis=0); ref = {tuple(v) for v in cand[inside_length(O[j], P[j], cand) > 1e-9].tolist()}
        ref -= {tuple(np.floor(P[j] / RES).astype(np.int64))}
        bad += set(got) != ref or len(got) != len(ref)
        man += len(got) != int(np.abs(np.floor(P[j] / RES) - np.floor(O[j] / RES)).sum())
    return dict(hand=[a, b, c], random_mismatch=int(bad), manhattan_mismatch=int(man), PASS=bool(a and b and c and bad == 0 and man == 0))


def inside_length(o, p, V, res=RES):
    """Exact length (m) of the segment o-p inside each voxel of V (slab method), independent of ray_keys."""
    d = p - o; lo, hi = V * res, (V + 1) * res; t0, t1 = np.zeros(len(V)), np.ones(len(V))
    for i in range(3):
        if d[i] == 0:
            out = (o[i] < lo[:, i]) | (o[i] >= hi[:, i]); t1[out] = -1; continue
        u, w = (lo[:, i] - o[i]) / d[i], (hi[:, i] - o[i]) / d[i]; t0 = np.maximum(t0, np.minimum(u, w)); t1 = np.minimum(t1, np.maximum(u, w))
    return np.maximum(t1 - t0, 0) * np.linalg.norm(d)


def k2():
    L1 = np.zeros(1, np.float32); update(L1, [], [0]); [update(L1, [0], []) for _ in range(10)]
    L2 = np.zeros(1, np.float32); [update(L2, [], [0]) for _ in range(5)]; v5 = float(L2[0]); [update(L2, [0], []) for _ in range(3)]
    r = dict(one_hit_ten_miss=float(L1[0]), five_hits=v5, then_three_miss=float(L2[0]))
    r["PASS"] = bool(abs(r["one_hit_ten_miss"] - LMIN) < 1e-6 and abs(v5 - LMAX) < 1e-6 and abs(r["then_three_miss"] - (LMAX + 3 * LFREE)) < 1e-5
                     and abs(LMIN + 2.0000) < 1e-3 and abs(LMAX - 3.5110) < 1e-3 and abs(r["then_three_miss"] - 2.295) < 1e-3)
    return r


def k3():
    rng = np.random.default_rng(17); shift = np.array([0.037, 0.023, 0.051])           # walls off the voxel faces
    W = M.room(rng) + shift; E0, E1, E2 = np.array([[1.0, 2.0, 1.5], [2.0, 1.0, 1.5], [2.0, 3.0, 1.5]]) + shift
    Cl = np.array([3.5, 2.0, 1.5]) + shift + rng.normal(0, 0.03, (300, 3))
    tracked = np.unique(A.pack(np.floor(np.r_[W, Cl] / RES).astype(np.int64))); Lo = np.zeros(len(tracked), np.float32)
    scans = [(E0, np.r_[W, Cl])] + [(o, W) for o in (E0, E1, E2) for _ in range(10)]
    for o, p in scans:
        f, c, _ = sweep_update(np.repeat(o[None], len(p), 0), p, tracked); update(Lo, f, c)
    occ = lambda X: Lo[np.searchsorted(tracked, A.pack(np.floor(X / RES).astype(np.int64)))] > 0
    r = dict(cluster_removed=float(1 - occ(Cl).mean()), wall_kept=float(occ(W).mean()))
    r["PASS"] = bool(r["cluster_removed"] >= 0.95 and r["wall_kept"] >= 0.99); return r


# ---------------------------------------------------------------- scoring
def class_recall(P, keep, ch01, ch05, TS, TT, nb, rng):
    t = np.load(Path(ch01) / "tls.npz"); G = t["xyz"].astype(np.float64) + t["offset"]
    Lb = np.load(Path(ch05) / "labels.npz"); Lb = Lb[Lb.files[0]]
    path = S.interp(TS, TT, np.arange(TS[0], TS[-1], 0.5))[:, :3, 3]; path = path[np.isfinite(path[:, 0])]
    near = cKDTree(path).query(G, distance_upper_bound=15)[0] < 15; G, Lb = G[near], Lb[near]
    h0 = cKDTree(P).query(G, distance_upper_bound=M.TAU, workers=-1)[0] < M.TAU
    h1 = cKDTree(P[keep]).query(G, distance_upper_bound=M.TAU, workers=-1)[0] < M.TAU
    kb = blocks(G, 10, G[:, :2].min(0)); out = {}
    for c, name in ((3, "thin"), (4, "vegetated"), (1, "planar"), (2, "edge")):
        m = Lb == c
        if m.sum() == 0:
            continue
        b0, b1 = boot([kb[m], kb[m]], [h0[m], h1[m]], nb, rng); se = float((b1 - b0).std())
        out[name] = dict(points=int(m.sum()), control=float(h0[m].mean()), carved=float(h1[m].mean()),
                         diff=float(h1[m].mean() - h0[m].mean()), diff_se=se, differs=bool(abs(h1[m].mean() - h0[m].mean()) > 1.96 * se), mde=2.8 * se)
    return out


def main(out, ch01, ch05, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True); M.init(out); nb = 200 if smoke else 2000
    SW, TS, TT = A.SW, A.TS, A.TT
    cov = np.nonzero(np.isfinite(S.interp(TS, TT, SW.t)[:, 0, 0]) & np.isfinite(S.interp(TS, TT, SW.t + 0.11)[:, 0, 0]))[0]
    if smoke:
        cov = cov[len(cov) // 2: len(cov) // 2 + 60]
    with RunRecord(out, dict(smoke=smoke, sweeps=len(cov), res_m=RES, l_occ=LOCC, l_free=LFREE, l_min=LMIN, l_max=LMAX, resamples=nb),
                   [S.tls_path("kb04"), S.seq_dir("kb04") / "raw/lidar-clouds.zip", Path(ch01) / "tls.npz", Path(ch05) / "labels.npz"]) as rec:
        rng = np.random.default_rng(17); res = dict(K1=k1(rng), K2=k2(), K3=k3()); log("K", res["K1"]["PASS"], res["K2"]["PASS"], res["K3"])
        log("build"); kept, R = M.build(out, cov, set(cov.tolist()), M.V5)
        P = np.concatenate([r["p"] for r in R]); n = np.concatenate([r["n"] for r in R]); del R; log("control", len(P))
        t0 = time.time(); tracked, Lo, n_rays, n_cross = carve(out, cov); res["carve_s"] = round(time.time() - t0, 1)
        k10 = A.pack(np.floor(P / M.V5).astype(np.int64) // 2); i = np.searchsorted(tracked, k10); i[i == len(tracked)] = 0
        found = tracked[i] == k10; keep = found & (Lo[i] > 0)
        res["A1"] = dict(returns_read=kept, rays_cast=n_rays, returns_in_control=int(n.sum()), crossings=n_cross)
        res["A1"]["PASS"] = bool(kept == n_rays == res["A1"]["returns_in_control"] and (smoke or kept == 202_706_152))
        res["A2"] = dict(control_points=len(P), in_tracked=int(found.sum()), PASS=bool(found.all()))
        res["voxels"] = dict(tracked=len(tracked), occupied=int((Lo > 0).sum()), at_min=int((Lo <= LMIN + 1e-6).sum()), at_max=int((Lo >= LMAX - 1e-6).sum()))
        res["removed"] = dict(points=int((~keep).sum()), share=float((~keep).mean()), returns=int(n[~keep].sum()),
                              share_single_return=float((~keep[n == 1]).mean()), share_multi_return=float((~keep[n > 1]).mean()))
        log("removed", res["removed"])
        tk = np.floor(P[:, :2] / M.TILE).astype(np.int64); keys = [tuple(int(x) for x in k) for k in np.unique(tk, axis=0)]
        (out / "samples").mkdir(exist_ok=True)
        for k in keys:
            m = np.all(tk == k, 1); np.save(out / "samples" / f"{k[0]}_{k[1]}_points.npy", P[m].astype(np.float32))
            np.save(out / "samples" / f"{k[0]}_{k[1]}_carved.npy", P[m & keep].astype(np.float32))
        M.METHODS = ("points", "carved"); sc = M.score(out, keys, nb, TS, TT)
        s = {m_: dict(samples=sc["n_p"][m_], precision=sc["hits_p"][m_] / sc["n_p"][m_], recall=sc["hits_r"][m_] / sc["n_r"]) for m_ in M.METHODS}
        dp, dr = sc["bp"][1] - sc["bp"][0], sc["br"][1] - sc["br"][0]
        s["carved"].update(precision_diff=s["carved"]["precision"] - s["points"]["precision"], precision_diff_se=float(dp.std()),
                           recall_diff=s["carved"]["recall"] - s["points"]["recall"], recall_diff_se=float(dr.std()))
        for q in ("precision", "recall"):
            s["carved"][f"{q}_differs"] = bool(abs(s["carved"][f"{q}_diff"]) > 1.96 * s["carved"][f"{q}_diff_se"]); s["carved"][f"mde_{q}"] = 2.8 * s["carved"][f"{q}_diff_se"]
        res["scores"] = s
        ref = (0.81423, 0.14499) if smoke else (0.55308, 0.90450)
        res["R1"] = dict(precision=s["points"]["precision"], recall=s["points"]["recall"], expected=ref,
                         PASS=bool(abs(s["points"]["precision"] - ref[0]) < 1e-5 and abs(s["points"]["recall"] - ref[1]) < 1e-5))
        ref = (0.8142307197134219, 0.14498961790222106) if smoke else (0.5530766597037103, 0.9045213339157371)
        res["R1b"] = dict(precision=s["points"]["precision"], recall=s["points"]["recall"], expected=ref,
                          PASS=bool(abs(s["points"]["precision"] - ref[0]) < 1e-12 and abs(s["points"]["recall"] - ref[1]) < 1e-12))
        log("classes"); res["classes"] = class_recall(P, keep, ch01, ch05, TS, TT, nb, np.random.default_rng(1717))
        for f in (out / "samples").glob("*.npy"):
            f.unlink()
        res["PASS"] = bool(all(res[c]["PASS"] for c in ("K1", "K2", "K3", "A1", "A2", "R1", "R1b"))); rec.extra["PASS"] = res["PASS"]
        (out / "carve.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], a[1], a[2], "--smoke" in sys.argv)
