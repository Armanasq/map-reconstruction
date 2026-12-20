"""Chapter 38 lab: moving objects within a session, and change between two sessions.

    python -W error -m labs.ch38.change OUT_DIR [--smoke]

One instrument serves every part: a visibility test against a sweep's range image. A sweep's de-skewed returns are
expressed in the LiDAR frame at the sweep's median time and binned by ring and by 0.6 deg of azimuth (the QT64's
firing step); each cell keeps its nearest return. A map point is tested by a sweep when it lies within RMAX of the
sensor, its azimuth falls in a cell, and its elevation is within atan(VOX/2 / r) + 0.1 deg of that cell's return. It
is then 'through' if the cell's nearest return lies beyond it by more than tau = max(0.15 m, 2 % of r), 'consistent'
if within tau, and 'occluded' (no information) if nearer. Using the nearest return makes 'through' conservative: every
echo of the cell passed the point.

Region: Chapter 20's 2 x 2 block of 25 m squares (x -50..0 m, y -25..25 m), chosen there by a rule that reads no
survey. Maps: 10 cm voxels of the returns within RMAX = 30 m (centroid, first and last time, distinct sweeps).
Poses: the dataset's reference trajectories, which share the survey's frame, so sessions need no registration here
(Chapter 39 does that part). The survey is used only to evaluate.

38.1 Within a session (Keble 04). Ten synthetic walkers (Chapter 20's: upright cylinders r 0.3 m, from 2.0 to 0.2 m
below the sensor, 1.2 m/s for 60 s past a random point of the path inside the region) are inserted into the real
returns of every sweep used, so that the returns they cause are labelled exactly. A voxel counts as walker if at
least half its returns hit a walker. Each voxel is tested only by sweeps at least GAP = 10 s outside the interval in
which it was observed. Detector V flags a voxel if through >= 2 and through >= consistent. Detector C (count filter,
Chapter 20) flags a voxel that holds returns of fewer than 3 sweeps.
38.2 Between sessions. Maps of Keble 03 and of the two halves of Keble 04 (split at its middle time). Cross: the 03 map
tested by the 04 sweeps and the 04 map by the 03 sweeps. Control: 04a tested by 04b and 04b by 04a. A voxel is
compared if through + consistent >= 2 and flagged by detector V's rule. Measure: the flagged share of compared
voxels, cross minus control, per 10 m block, with a block bootstrap (200 resamples).
38.3 Attribution: the share of flagged voxels within 5 cm of the survey (structure that the survey, taken on another
day, also holds) and beyond 10 cm, for cross and control.

Checks, written before the first run:
 K1 (known answer, independent tool) a synthetic sweep cast by Open3D's RaycastingScene in a 20 x 16 x 5 m room with a
    pillar, 64 rings over -52..52 deg, 600 azimuths: 1,000 points halfway along random rays are 'through' (all of
    those tested, and at least 90 % tested), the 1,000 hit points themselves are 'consistent' (all), and 1,000
    points 1 m behind hit points are never 'through'
 K2 (known answer, construction) a 1 m cube of surface points every 2 cm, placed on open ground 6 m to the side of the
    04 path in the region, where neither map has a point, inserted into the 03 map: at least 90 % of its tested
    points are flagged by the 04 sweeps
 K3 (accounting) every voxel's distinct-sweep count <= the sweeps used; the returns stored in the voxels equal the
    returns inside the region counted separately in each sweep
Predictions, not checks: 38.1 detector V finds >= 80 % of the tested walker voxels and flags <= 2 % of the non-walker
voxels within 5 cm of the survey; detector C finds more walker voxels but flags more surveyed voxels than V. 38.2 the
cross-session flagged share exceeds the control's, and the difference is detectable (its 95 % interval excludes 0).
Answerability of 38.2 (written before the full run): MDE = 2.8 x the bootstrap se of cross minus control from the
smoke run scaled by sqrt(smoke blocks / full blocks); the full run answers the question if the MDE is below 1
percentage point.
History: the first smoke run stopped before K2 was measured: no site for the cube was ever accepted, because the
emptiness test was a 0.75 m ball around the cube's centre, 0.6 m above the ground, which always held ground points.
The test now looks for map points inside the cube's footprint (plus 0.25 m) between 5 cm and 1.2 m above the ground.
K2's criterion is unchanged.
SMOKE (--smoke): every 20th sweep for maps and for tests. Full: every 2nd sweep for maps, every 5th for tests.
"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import labs.ch20.obs as O20
from recon3d import spires as SP
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord

LO, HI = np.array([-50.0, -25.0]), np.array([0.0, 25.0])
VOX, RMAX, GAP, NAZ, ELTOL0, TAU0, TAUR, MINTH = 0.10, 30.0, 10.0, 600, np.radians(0.1), 0.15, 0.02, 2
W = int(os.environ.get("WORKERS", "8")); _G = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def pack(k):
    k = k.astype(np.int64) + (1 << 20); return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


# ---------------------------------------------------------------- the visibility test
def range_image(p, o_mid, R):
    """Cells (ring-free: elevation kept per cell) of one sweep: dict of sorted cell ids -> nearest range, its elevation."""
    v = (p - o_mid) @ R; r = np.linalg.norm(v, axis=1); az = np.arctan2(v[:, 1], v[:, 0]); el = np.arcsin(np.clip(v[:, 2] / r, -1, 1))
    return dict(az=az, el=el, r=r)


def classify(img, ring, q, o_mid, R):
    """For points q: code 0 untested, 1 through, 2 consistent, 3 occluded, against the sweep image (per-return az, el, r, ring)."""
    a = np.floor((img["az"] + np.pi) / (2 * np.pi / NAZ)).astype(np.int64) % NAZ; cell = ring.astype(np.int64) * NAZ + a
    order = np.lexsort((img["r"], cell)); cs = cell[order]; first = np.r_[True, cs[1:] != cs[:-1]]
    ucell, rmin, elc = cs[first], img["r"][order][first], img["el"][order][first]
    ring_el = np.full(64, np.nan); rr = ucell // NAZ
    for k in np.unique(rr):
        ring_el[k] = np.median(elc[rr == k])
    v = (q - o_mid) @ R; rq = np.linalg.norm(v, axis=1); azq = np.arctan2(v[:, 1], v[:, 0]); elq = np.arcsin(np.clip(v[:, 2] / np.maximum(rq, 1e-9), -1, 1))
    aq = np.floor((azq + np.pi) / (2 * np.pi / NAZ)).astype(np.int64) % NAZ; tol = np.arctan(VOX / 2 / np.maximum(rq, 1e-9)) + ELTOL0
    code = np.zeros(len(q), np.int8); best = np.full(len(q), np.inf); bi = np.full(len(q), -1)
    for k in np.nonzero(np.isfinite(ring_el))[0]:                       # candidate rings near the query's elevation
        near = np.abs(ring_el[k] - elq) < np.radians(3.0)
        if not near.any():
            continue
        idx = np.nonzero(near)[0]; c = k * NAZ + aq[idx]; j = np.searchsorted(ucell, c); j = np.minimum(j, len(ucell) - 1)
        hit = ucell[j] == c; d = np.abs(elc[j] - elq[idx]); better = hit & (d < best[idx])
        best[idx[better]] = d[better]; bi[idx[better]] = j[better]
    ok = (bi >= 0) & (best <= tol) & (rq <= RMAX) & (rq > 0.5)
    tau = np.maximum(TAU0, TAUR * rq); rm = np.where(ok, rmin[np.maximum(bi, 0)], np.nan)
    code[ok & (rm > rq + tau)] = 1; code[ok & (np.abs(rm - rq) <= tau)] = 2; code[ok & (rm < rq - tau)] = 3
    return code


# ---------------------------------------------------------------- sweeps
def sweep(key, i, walkers=None):
    S = _G["S"][key]; ts, T = _G["traj"][key]; a = S[int(i)]
    d = SP.deskew(a, ts, T, rmax=RMAX); keep = ~SP.dual_duplicate_mask(a)[d["keep"]]
    p, o, t, ring = d["p"][keep], d["o"][keep], d["t"][keep], d["ring"][keep]
    tm = float(np.median(t)) if len(t) else np.nan; Gm = SP.interp(ts, T, [tm])[0] @ SP.T_BASE_LIDAR
    hit = np.zeros(len(p), bool)
    if walkers is not None and len(p):
        O20.G["walkers"] = walkers; p, hit = O20.walkers_hit(p, o, t - _G["t0"][key], o[:, 2])
    return dict(p=p, o=o, t=t, ring=ring, hit=hit, tm=tm, o_mid=Gm[:3, 3], R=Gm[:3, :3])


def _init(keys):
    _G["S"] = {k: SP.Sweeps(k) for k in keys}


def _map_chunk(job):
    key, idx, walkers = job; rows = []; nret = 0
    for i in idx:
        s = sweep(key, i, walkers); m = np.all((s["p"][:, :2] >= LO) & (s["p"][:, :2] < HI), 1); nret += int(m.sum())
        if not m.any():
            continue
        k = pack(np.floor(s["p"][m] / VOX)); u, inv = np.unique(k, return_inverse=True); inv = inv.ravel()
        n = np.bincount(inv); sm = np.stack([np.bincount(inv, s["p"][m][:, c]) for c in range(3)], 1); wh = np.bincount(inv, s["hit"][m])
        rows.append((u, sm, n, wh, np.full(len(u), s["tm"])))
    if not rows:
        return None
    u, sm, n, wh, tm = (np.concatenate(x) for x in zip(*rows)); return reduce_rows(u, sm, n, wh, tm, tm, np.ones(len(u), np.int64)), nret


def reduce_rows(u, sm, n, wh, t0, t1, ns):
    uu, inv = np.unique(u, return_inverse=True); inv = inv.ravel(); m = len(uu)
    S3 = np.stack([np.bincount(inv, sm[:, c], m) for c in range(3)], 1)
    a = np.full(m, np.inf); np.minimum.at(a, inv, t0); b = np.full(m, -np.inf); np.maximum.at(b, inv, t1)
    return uu, S3, np.bincount(inv, n, m), np.bincount(inv, wh, m), a, b, np.bincount(inv, ns, m)


def build_map(key, idx, walkers=None):
    jobs = [(key, c, walkers) for c in np.array_split(idx, max(len(idx) // 40, 1))]
    with Pool(W, initializer=_init, initargs=([key],)) as pool:
        parts = [r for r in pool.imap_unordered(_map_chunk, jobs) if r is not None]
    u, sm, n, wh, t0, t1, ns = reduce_rows(*(np.concatenate(x) for x in zip(*[q[0] for q in parts])))
    return dict(key=u, xyz=sm / n[:, None], n=n, walker=wh, t0=t0, t1=t1, nsw=ns, returns=sum(q[1] for q in parts))


def _test_chunk(job):
    key, idx, walkers = job; M = _G["M"]; P, t0, t1 = M["xyz"], M["t0"], M["t1"]; cnt = np.zeros((len(P), 4), np.int32)
    for i in idx:
        s = sweep(key, i, walkers)
        if not len(s["p"]):
            continue
        q = _G["grid"].query_ball_point(s["o_mid"][:2], RMAX)
        if not q:
            continue
        q = np.asarray(q)
        if _G["gap"]:
            q = q[(s["tm"] < t0[q] - GAP) | (s["tm"] > t1[q] + GAP)]
        img = range_image(s["p"], s["o_mid"], s["R"]); code = classify(img, s["ring"], P[q], s["o_mid"], s["R"])
        np.add.at(cnt, (q, code), 1)
    return cnt


def test(M, key, idx, walkers=None, gap=False):
    """Per map voxel: counts of untested, through, consistent, occluded over the sweeps idx of session key."""
    _G.update(M=M, grid=cKDTree(M["xyz"][:, :2]), gap=gap)
    jobs = [(key, c, walkers) for c in np.array_split(idx, max(len(idx) // 30, 1))]
    with Pool(W, initializer=_init, initargs=([key],)) as pool:
        out = np.zeros((len(M["xyz"]), 4), np.int64)
        for c in pool.imap_unordered(_test_chunk, jobs):
            out += c
    return out


def flagged(cnt):
    return (cnt[:, 1] >= MINTH) & (cnt[:, 1] >= cnt[:, 2])


# ---------------------------------------------------------------- checks
def check_k1(rng):
    import open3d as o3d
    sc = o3d.t.geometry.RaycastingScene()
    room = o3d.geometry.TriangleMesh.create_box(20, 16, 5).translate((-10, -8, -2)); room.compute_triangle_normals()
    pillar = o3d.geometry.TriangleMesh.create_box(1, 1, 5).translate((3, 2, -2))
    for m in (room, pillar):
        sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    el = np.radians(np.linspace(-52, 52, 64)); az = (np.arange(NAZ) + 0.5) * 2 * np.pi / NAZ - np.pi
    E, A = np.meshgrid(el, az, indexing="ij"); d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    rays = np.hstack([np.zeros_like(d), d]).astype(np.float32); th = sc.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().astype(np.float64)
    ok = np.isfinite(th) & (th <= RMAX); ring = np.repeat(np.arange(64), NAZ)[ok]; p = d[ok] * th[ok, None]; R = np.eye(3); o = np.zeros(3)
    img = range_image(p, o, R); pick = rng.choice(len(p), 1000, replace=False)
    half = classify(img, ring, p[pick] * 0.5, o, R); on = classify(img, ring, p[pick], o, R)
    behind = classify(img, ring, p[pick] + d[ok][pick] * 1.0, o, R)
    res = dict(half_tested=float((half > 0).mean()), half_through_of_tested=float((half[half > 0] == 1).mean()),
               on_consistent=float((on == 2).mean()), behind_through=int((behind == 1).sum()))
    res["PASS"] = bool(res["half_tested"] >= 0.9 and res["half_through_of_tested"] == 1.0 and res["on_consistent"] == 1.0 and res["behind_through"] == 0)
    return res


def cube(c, z0, step=0.02):
    g = np.arange(0, 1 + 1e-9, step); A, B = np.meshgrid(g, g); A, B = A.ravel(), B.ravel(); f = []
    for ax in range(3):
        for v in (0.0, 1.0):
            X = np.empty((len(A), 3)); X[:, ax] = v; X[:, [i for i in range(3) if i != ax]] = np.stack([A, B], 1); f.append(X)
    X = np.unique(np.round(np.vstack(f), 6), axis=0); return X + np.array([c[0] - 0.5, c[1] - 0.5, z0])


def block_boot(vals_a, vals_b, blk, rng, nb=200):
    """Flagged share difference a - b (each a 0/1 array over its own voxels) by 10 m block, resampling the blocks."""
    ub = np.union1d(np.unique(blk[0]), np.unique(blk[1])); ia = np.searchsorted(ub, blk[0]); ib = np.searchsorted(ub, blk[1])
    na, fa = np.bincount(ia, minlength=len(ub)), np.bincount(ia, vals_a, len(ub)); nb_, fb = np.bincount(ib, minlength=len(ub)), np.bincount(ib, vals_b, len(ub))
    d0 = fa.sum() / na.sum() - fb.sum() / nb_.sum(); ds = []
    for _ in range(nb):
        s = rng.integers(0, len(ub), len(ub)); ds.append(fa[s].sum() / max(na[s].sum(), 1) - fb[s].sum() / max(nb_[s].sum(), 1))
    return dict(diff=float(d0), se=float(np.std(ds)), blocks=int(len(ub)))


def blocks_of(P):
    k = np.floor((P[:, :2] - LO) / 10.0).astype(np.int64); return k[:, 0] * 100 + k[:, 1]


# ---------------------------------------------------------------- main
def main(out, smoke):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(38)
    em, et = (20, 20) if smoke else (2, 5)
    cfg = dict(region=[LO.tolist(), HI.tolist()], vox=VOX, rmax=RMAX, gap=GAP, naz=NAZ, tau=[TAU0, TAUR], min_through=MINTH,
               every_map=em, every_test=et, walkers=[O20.NW, O20.WR, O20.WV, O20.WT], smoke=smoke)
    seqs = {k: SP.seq_dir(k) for k in ("kb03", "kb04")}
    inputs = [seqs[k] / f for k in seqs for f in ("raw/lidar-clouds.zip", "processed/trajectory/gt-tum.txt")] + [SP.tls_path("kb04")]
    with RunRecord(out, cfg, inputs):
        _G["traj"] = {k: SP.tum(seqs[k] / "processed/trajectory/gt-tum.txt") for k in seqs}
        _G["t0"] = {}; St = {}
        for k in seqs:
            St[k] = SP.Sweeps(k).t; _G["t0"][k] = float(St[k][0])
        res = dict(config=cfg); res["K1"] = check_k1(rng); log("K1", res["K1"])
        # survey of the region, evaluation only
        Gs = xyz(read_pcd(SP.tls_path("kb04"))).astype(np.float64); Gs = Gs[np.all((Gs[:, :2] >= LO - 1) & (Gs[:, :2] < HI + 1), 1)]; tree = cKDTree(Gs); del Gs
        sdist = lambda P: tree.query(P, distance_upper_bound=1.0, workers=W)[0]

        # 38.1 walkers in Keble 04
        k = "kb04"; ts, T = _G["traj"][k]; idx_all = np.arange(len(St[k])); pos = SP.interp(ts, T, St[k])[:, :3, 3]
        inreg = np.nonzero(np.isfinite(pos[:, 0]) & np.all((pos[:, :2] >= LO) & (pos[:, :2] < HI), 1))[0]
        tw = rng.choice(inreg, O20.NW); hd = rng.uniform(0, 2 * np.pi, O20.NW)
        walkers = [dict(t0=float(St[k][tw[i]] - St[k][0]), c=pos[tw[i], :2] + rng.normal(0, 4, 2), v=O20.WV * np.array([np.cos(hd[i]), np.sin(hd[i])])) for i in range(O20.NW)]
        mi, ti = idx_all[::em], idx_all[::et]
        M = build_map(k, mi, walkers); log("38.1 map", len(M["xyz"])); cnt = test(M, k, ti, walkers, gap=True)
        wv = M["walker"] >= 0.5 * M["n"]; tested = (cnt[:, 1] + cnt[:, 2]) >= 1; fV = flagged(cnt); fC = M["nsw"] < 3
        sd = sdist(M["xyz"]); on = sd <= 0.05; off = sd > 0.10
        r1 = dict(voxels=int(len(wv)), walker_voxels=int(wv.sum()), walker_tested=int((wv & tested).sum()), walker_returns_stored=int(M["walker"].sum()))
        for name, f in (("V", fV), ("C", fC)):
            r1[name] = dict(recall_tested=float(f[wv & tested].mean()), recall_all=float(f[wv].mean()),
                            flag_rate_surveyed=float(f[~wv & on].mean()), flag_rate_off_survey=float(f[~wv & off].mean()),
                            flag_rate_nonwalker=float(f[~wv].mean()), flagged_nonwalker=int((f & ~wv).sum()))
        r1["surveyed_nonwalker"] = int((~wv & on).sum()); r1["off_survey_nonwalker"] = int((~wv & off).sum())
        r1["K3"] = dict(max_nsw=int(M["nsw"].max()), sweeps_used=int(len(mi)), returns_stored=int(M["n"].sum()), returns_counted=int(M["returns"]),
                        PASS=bool(M["nsw"].max() <= len(mi) and int(M["n"].sum()) == int(M["returns"])))
        res["38.1"] = r1; log("38.1", json.dumps(r1)[:600])
        np.savez_compressed(out / "within.npz", xyz=M["xyz"].astype(np.float32), cnt=cnt.astype(np.int32), walker=wv, nsw=M["nsw"].astype(np.int32), sdist=sd.astype(np.float32))
        del M, cnt

        # 38.2 sessions
        mid = 0.5 * (St["kb04"][0] + St["kb04"][-1]); i04 = np.arange(len(St["kb04"])); i03 = np.arange(len(St["kb03"]))
        a04, b04 = i04[St["kb04"] < mid], i04[St["kb04"] >= mid]
        maps = {"03": build_map("kb03", i03[::em]), "04": build_map("kb04", i04[::em]), "04a": build_map("kb04", a04[::em]), "04b": build_map("kb04", b04[::em])}
        log("maps", {n: len(m["xyz"]) for n, m in maps.items()})
        # K2: cube on open ground 6 m to the side of the 04 path, empty in both maps
        P03, P04 = maps["03"]["xyz"], maps["04"]["xyz"]; t03, t04, t04xy = cKDTree(P03), cKDTree(P04), cKDTree(P04[:, :2]); k2 = None
        mids = inreg[np.argsort(np.abs(St["kb04"][inreg] - mid))]
        for j in mids[:400]:
            Gm = SP.interp(ts, T, [St["kb04"][j]])[0]; side = Gm[:3, :3] @ np.array([0, 1.0, 0]); side[2] = 0; side /= np.linalg.norm(side)
            for sgn in (1, -1):
                c = Gm[:3, 3] + sgn * 6 * side
                if not np.all((c[:2] >= LO + 2) & (c[:2] < HI - 2)):
                    continue
                gz = P04[t04xy.query_ball_point(c[:2], 1.0)]
                if len(gz) < 20 or np.ptp(gz[:, 2]) > 0.3:
                    continue
                z0 = float(np.median(gz[:, 2])) + 0.05; X = cube(c, z0)
                if not any(np.any(np.all(np.abs(Pm[:, :2] - c[:2]) <= 0.75, 1) & (Pm[:, 2] > z0 + 0.05) & (Pm[:, 2] < z0 + 1.25)) for Pm in (P03, P04)):
                    k2 = X; break
            if k2 is not None:
                break
        if k2 is None:
            k2 = np.zeros((0, 3)); log("K2: no site for the cube")
        n03 = len(P03); M03 = dict(maps["03"]); M03["xyz"] = np.vstack([P03, k2]); M03["t0"] = np.r_[maps["03"]["t0"], np.full(len(k2), St["kb03"][len(i03) // 2])]
        M03["t1"] = np.r_[maps["03"]["t1"], np.full(len(k2), St["kb03"][len(i03) // 2])]
        c03 = test(M03, "kb04", i04[::et]); box = c03[n03:]; bt = (box[:, 1] + box[:, 2]) >= 1
        res["K2"] = dict(centre=k2.mean(0).round(2).tolist() if len(k2) else None, points=int(len(k2)), tested=int(bt.sum()), flagged_of_tested=float(flagged(box)[bt].mean()) if bt.any() else None)
        res["K2"]["PASS"] = bool(bt.any() and res["K2"]["flagged_of_tested"] >= 0.9); log("K2", res["K2"])
        cnts = {"03|04": c03[:n03], "04|03": test(maps["04"], "kb03", i03[::et]), "04a|04b": test(maps["04a"], "kb04", b04[::et]), "04b|04a": test(maps["04b"], "kb04", a04[::et])}
        r2, fl = {}, {}
        for name, c in cnts.items():
            P = maps[name.split("|")[0]]["xyz"]; comp = (c[:, 1] + c[:, 2]) >= 2; f = flagged(c) & comp; sd = sdist(P[comp])
            fl[name] = (P[comp], f[comp]); ff = f[comp]
            r2[name] = dict(voxels=int(len(P)), compared=int(comp.sum()), flagged=int(f.sum()), flagged_share=float(ff.mean()),
                            flagged_within_5cm_of_survey=float((sd[ff] <= 0.05).mean()) if ff.any() else None,
                            flagged_beyond_10cm=float((sd[ff] > 0.10).mean()) if ff.any() else None,
                            compared_within_5cm=float((sd <= 0.05).mean()))
            np.savez_compressed(out / f"cmp_{name.replace('|', '_')}.npz", xyz=P.astype(np.float32), cnt=c.astype(np.int32))
        cross_P = np.vstack([fl["03|04"][0], fl["04|03"][0]]); cross_f = np.r_[fl["03|04"][1], fl["04|03"][1]]
        ctrl_P = np.vstack([fl["04a|04b"][0], fl["04b|04a"][0]]); ctrl_f = np.r_[fl["04a|04b"][1], fl["04b|04a"][1]]
        r2["cross_minus_control"] = block_boot(cross_f.astype(float), ctrl_f.astype(float), (blocks_of(cross_P), blocks_of(ctrl_P)), rng)
        res["38.2"] = r2; log("38.2", json.dumps(r2)[:800])
        res["PASS"] = bool(res["K1"]["PASS"] and res["K2"]["PASS"] and r1["K3"]["PASS"])
        (out / "change.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
