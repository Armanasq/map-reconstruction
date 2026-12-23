"""Chapter 39 lab: one map of Keble College from four sessions.

    python -W error -m labs.ch39.site OUT_DIR [--smoke] [--all-clouds]

Inputs per session (Keble 02, 03, 04, 05): the dataset's de-skewed VILENS-SLAM clouds (base frame, one per keyframe)
placed with that session's own VILENS-SLAM trajectory, so each session map lives in its own frame. Nothing here reads
the reference trajectories or the survey except to evaluate (marked 'evaluation').
39.1 Registration of every pair: FPFH on 0.5 m voxels with the fixed-seed RANSAC of Chapter 27, then point-to-plane
ICP on 0.2 m voxels (max distance 1.0 m, then 0.3 m). The session graph is merged into Keble 04's frame along the
spanning tree of the pairs with the largest overlap (share of source voxels within 0.3 m of the target after
registration).
39.2 Out-of-core: the merged 5 cm voxel map is built tile by tile (25 m squares, one session at a time, each tile
merged into its own file) and in memory. The memory each needs is counted, not sampled: the whole key array against
the largest tile plus the largest session (peak resident memory only rises within a process, so it cannot separate
two builds run one after the other).
39.3 Consistency without the survey: the closure of every cycle of three sessions (translation and rotation of
T_ca T_bc T_ab, with T_ab mapping frame a into frame b), and the overlap residual (median distance of a session's voxels to the merged map of the others,
inside the overlap).
39.4 Coverage: survey recall at 10 cm (evaluation) per session and merged, on the survey thinned to 10 cm voxels.
Frontier cells from the data alone: a 1 m grid in x and y; cells that rays passed through (2-D traversal from the
keyframe position to every 20th point) are free; cells holding map points are seen; a frontier cell is free and
touches (8-neighbour) a cell that is neither.
Evaluation reference for 39.1: A_k, the rigid fit of session k's VILENS trajectory onto its reference trajectory
(Umeyama, positions at common times). The reference relative transform of k into 04 is A_04^-1 A_k; it carries each
VILENS trajectory's own error (ATE about 0.16 m), so registration errors smaller than that cannot be resolved.

Checks, written before the first run:
 K1 (known answer, construction) Keble 04's map moved by a rotation of 30 deg about z and (5, -3, 0.5) m is registered
    back to itself within 2 cm and 0.05 deg
 K2 (accounting) the tiled map holds exactly the voxels of the in-memory map: same keys, same counts
 K3 (accounting) the cloud count per session equals the number of .pcd files in its archive (smoke: those used)
Predictions, not checks: every pair with overlap above 20 % registers within 0.5 m and 1 deg of the reference
transform; every three-session cycle closes within 0.2 m and 0.5 deg; merged recall exceeds the best single session's
by at least 0.05; the largest tile holds less than a third of the merged voxels; at least half of the survey
points the merged map misses lie within 5 m of a frontier cell.
History: the first smoke run reported cycle closures of 1.7 to 15.3 m while every pair lay within 0.18 m of the
reference transform, which the reference transforms (they compose to the identity exactly) rule out. Cause: the cycle
was multiplied in the wrong order. get(a, b) maps frame a into frame b, so the loop a -> b -> c -> a is
T_ca T_bc T_ab, not T_ab T_bc T_ca. Fixed; the cycle closure has no pass criterion, only the prediction below.
Defect found 22 Dec 2026, in the published runs: 137 of the 2,944 clouds were left out (5, 9, 66 and 57 of walks 02 to 05), 9 % of
walks 04 and 05, although every cloud's stamp is the stamp of a pose in its trajectory file. spires.interp gives NaN at a
stored pose when the gap before it is longer than max_gap, 1 s here, and _cloud skips such clouds. K3 did not see it: it
compares the clouds selected with the files in the archive, and `placed` only stands beside them. --all-clouds
(interp's keep_exact) places every cloud; without it the code runs as published. What it
costs, measured with the clouds placed by the reference transforms: the left-out clouds hold 0.5, 0.5, 6.0 and 4.2 % of each
walk's voxels, and with them the recall at 10 cm rises from 0.5540 (as in the record) to 0.5620 for walk 04, by 0.0045 for
walk 05, by less than 0.001 for 02 and 03, and by 0.0016 for the merged map. The registrations were not run again there.
Check added 22 Dec 2026, after the published runs and with their outcome known:
 K3b (accounting) every selected cloud is placed: the clouds that got a pose per session equal the clouds selected.
     The published full run fails it (800, 760, 658, 589 of 805, 769, 724, 646). K3 stays as written
Predictions for the full run with --all-clouds, written before it (registrations run again, from the fuller maps):
 A1 recall at 10 cm of walk 04, the hub, which no registration moves: 0.5620 within 0.0005 (measured beforehand with
    the clouds placed in the hub frame, so nearly a known answer)
 A2 recall of walks 02 and 03 within 0.002 of the published 0.3794 and 0.3651; walk 05 between 0.603 and 0.611
 A3 merged recall 0.7183 within 0.002 (published 0.7167)
 A4 merged voxels up by 1 to 4 % on 23,789,418
 A5 the distance of every pair from its reference transform changes by less than 3 cm, and the merge tree stays the same
 A6 cycle 03-04-05 still closes above 20 cm
 A7 the share of missed survey points within 5 m of a frontier cell stays below one half, between 24 and 30 %
Result of that run (results/ch39/all_clouds/full): K1 K2 K3 K3b PASS and A1 to A7 all hold; the global step of 03 > 04 lands
1.34 m from the reference (0.17 m in the first run) and ICP recovers it. The published record in results/ch39/full is unchanged.
The survey is now thinned in blocks of 4 million points, which gives the same 10 cm points in the same order with less memory.
Corrected 23 Dec 2026 (placement.py): the 0.16 m above is the error of single poses. The rigid fits average it, and the reference
transforms are uncertain by 4 to 11 cm. Recall at 10 cm also counts displaced surface as missed, and the closure of a cycle depends on
the walk it starts from; placement.py measures both in a way that does not.
SMOKE (--smoke): every 10th cloud of each session. Full: every cloud.
"""
import json, os, re, resource, sys, time, zipfile
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from labs.ch27 import register as R27
from labs.ch28 import odom as O
from recon3d import spires as SP
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord

KEYS = ("kb02", "kb03", "kb04", "kb05"); HUB = "kb04"
VOX, VOXR, TILE, GRID, RMAX = 0.05, 0.2, 25.0, 1.0, 40.0
ALL_CLOUDS = "--all-clouds" in sys.argv                                # see "Defect found" above
W = int(os.environ.get("WORKERS", "8")); reg = o3d.pipelines.registration


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def pack(k):
    k = k.astype(np.int64) + (1 << 20); return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def unpack(u):
    m = (1 << 21) - 1; return np.stack([(u >> 42) & m, (u >> 21) & m, u & m], 1) - (1 << 20)


def names_times(key):
    z = zipfile.ZipFile(SP.seq_dir(key) / "processed/vilens-slam/undist-clouds.zip")
    names = sorted(n for n in z.namelist() if n.endswith(".pcd"))
    t = np.array([int(a) + int(b) * 1e-9 for a, b in (re.search(r"cloud_(\d+)_(\d+)\.pcd", n).groups() for n in names)])
    return names, t


def _cloud(job):
    key, names, tq = job; z = zipfile.ZipFile(SP.seq_dir(key) / "processed/vilens-slam/undist-clouds.zip")
    tv, Tv = SP.tum(SP.seq_dir(key) / "processed/trajectory/vilens-slam-tum.txt"); out = []
    for n, t in zip(names, tq):
        p = xyz(read_pcd(z.read(n))).astype(np.float64); r = np.linalg.norm(p, axis=1); p = p[np.isfinite(r) & (r >= 1.0) & (r <= RMAX)]
        G = SP.interp(tv, Tv, [t], max_gap=1.0, keep_exact=ALL_CLOUDS)[0]
        if not np.isfinite(G).all():
            continue
        w = p @ G[:3, :3].T + G[:3, 3]; k = np.unique(pack(np.floor(w / VOX)))
        out.append((k, G[:3, 3].copy(), w[::20].astype(np.float32)))
    return out


def session(key, every):
    names, t = names_times(key); sel = np.arange(0, len(names), every)
    jobs = [(key, [names[i] for i in c], t[c]) for c in np.array_split(sel, max(len(sel) // 20, 1))]
    with Pool(W) as pool:
        parts = [x for r in pool.map(_cloud, jobs) for x in r]
    keys = np.unique(np.concatenate([p[0] for p in parts]))
    return dict(keys=keys, origins=np.array([p[1] for p in parts]), rays=[(p[1], p[2]) for p in parts], clouds=len(sel),
                archive=len(names), used=len(parts))


def centres(keys):
    return (unpack(keys) + 0.5) * VOX


def pcd(P, vox):
    return R27.cloud(P, vox)


def align(Ps, Pt):
    """Global step and two rounds of ICP: the transform of Ps onto Pt, and that of the global step alone."""
    S, T = pcd(Ps, VOXR), pcd(Pt, VOXR); T0 = R27.fpfh(S, T)
    T1 = reg.registration_icp(S, T, 1.0, T0, reg.TransformationEstimationPointToPlane(), reg.ICPConvergenceCriteria(max_iteration=60)).transformation
    T2 = reg.registration_icp(S, T, 0.3, T1, reg.TransformationEstimationPointToPlane(), reg.ICPConvergenceCriteria(max_iteration=60)).transformation
    return T2, T0


def register(Ps, Pt):
    T2, T0 = align(Ps, Pt)
    d = cKDTree(Pt).query(Ps @ T2[:3, :3].T + T2[:3, 3], distance_upper_bound=0.3, workers=W)[0]
    return T2, float(np.isfinite(d).mean()), T0


def ref_frame(key):
    """Evaluation: rigid transform taking session key's VILENS frame onto the survey frame."""
    tv, Tv = SP.tum(SP.seq_dir(key) / "processed/trajectory/vilens-slam-tum.txt"); tg, Tg = SP.tum(SP.seq_dir(key) / "processed/trajectory/gt-tum.txt")
    G = SP.interp(tg, Tg, tv); ok = np.isfinite(G[:, 0, 0]); Rm, t = O.umeyama(G[ok, :3, 3], Tv[ok, :3, 3])
    A = np.eye(4); A[:3, :3] = Rm; A[:3, 3] = t; e = G[ok, :3, 3] - (Tv[ok, :3, 3] @ Rm.T + t)
    return A, float(np.sqrt((e ** 2).sum(1).mean()))


def transform_keys(keys, T):
    return np.unique(pack(np.floor((centres(keys) @ T[:3, :3].T + T[:3, 3]) / VOX)))


def tiled_build(sessions, Tm, out):
    """Merged voxel keys written per 25 m tile, one session at a time; returns tile file list."""
    d = out / "tiles"; d.mkdir(exist_ok=True); files = set()
    for k in KEYS:
        keys = transform_keys(sessions[k]["keys"], Tm[k]); C = centres(keys); tk = np.floor(C[:, :2] / TILE).astype(np.int64)
        order = np.lexsort((tk[:, 1], tk[:, 0])); tk, keys = tk[order], keys[order]; cut = np.r_[0, np.nonzero(np.any(np.diff(tk, axis=0), 1))[0] + 1, len(tk)]
        for a, b in zip(cut[:-1], cut[1:]):
            f = d / f"t_{tk[a, 0]}_{tk[a, 1]}.npy"; new = keys[a:b]
            if f.exists():
                new = np.union1d(np.load(f), new)
            np.save(f, new); files.add(f)
        del keys, C, tk
    return sorted(files)


def frontier(sessions, Tm, keys_m):
    """1 m cells: free (2-D ray traversal), seen (map voxels), frontier = free next to neither."""
    seen = set(map(tuple, np.unique(np.floor(centres(keys_m)[:, :2] / GRID).astype(np.int64), axis=0)))
    free = set()
    for k in KEYS:
        T = Tm[k]
        for o, pts in sessions[k]["rays"]:
            o2 = (T[:3, :3] @ o + T[:3, 3])[:2]; q = (pts.astype(np.float64) @ T[:3, :3].T + T[:3, 3])[:, :2]
            n = np.maximum(np.ceil(np.linalg.norm(q - o2, axis=1) / (GRID / 2)).astype(int), 1)
            for m in np.unique(n):
                s = n == m; f = np.linspace(0, 1, m, endpoint=False)
                c = np.floor((o2 + f[None, :, None] * (q[s] - o2)[:, None, :]) / GRID).astype(np.int64).reshape(-1, 2)
                free.update(map(tuple, np.unique(c, axis=0)))
    free -= seen; front = []
    for c in free:
        if any((c[0] + a, c[1] + b) not in free and (c[0] + a, c[1] + b) not in seen for a in (-1, 0, 1) for b in (-1, 0, 1)):
            front.append(c)
    return np.array(front, float) * GRID + GRID / 2, len(free), len(seen)


def survey_10cm(Ah):
    """Evaluation: the survey moved by Ah, one point per 10 cm voxel (its centre), sorted by voxel index x, y, z."""
    a = read_pcd(SP.tls_path(HUB)); parts = []
    for i in range(0, len(a), 4_000_000):
        parts.append(np.unique(pack(np.floor((xyz(a[i:i + 4_000_000]).astype(np.float64) @ Ah[:3, :3].T + Ah[:3, 3]) / 0.1))))
    return unpack(np.unique(np.concatenate(parts))) * 0.1 + 0.05


def main(out, smoke):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); every = 10 if smoke else 1
    cfg = dict(keys=KEYS, hub=HUB, vox=VOX, vox_reg=VOXR, tile=TILE, grid=GRID, rmax=RMAX, every=every, smoke=smoke, all_clouds=ALL_CLOUDS)
    inputs = [SP.seq_dir(k) / f for k in KEYS for f in ("processed/vilens-slam/undist-clouds.zip", "processed/trajectory/vilens-slam-tum.txt", "processed/trajectory/gt-tum.txt")] + [SP.tls_path("kb04")]
    with RunRecord(out, cfg, inputs):
        res = dict(config=cfg); sessions = {}
        for k in KEYS:
            sessions[k] = session(k, every); log(k, "voxels", len(sessions[k]["keys"]), "clouds", sessions[k]["used"])
        res["K3"] = {k: dict(archive=s["archive"], selected=s["clouds"], placed=s["used"]) for k, s in sessions.items()}
        res["K3"]["PASS"] = bool(all(s["clouds"] == len(range(0, s["archive"], every)) for s in sessions.values()))
        res["K3b"] = dict(not_placed={k: s["clouds"] - s["used"] for k, s in sessions.items()}, PASS=bool(all(s["used"] == s["clouds"] for s in sessions.values())))
        P = {k: centres(s["keys"]) for k, s in sessions.items()}
        # K1
        Tk = np.eye(4); c, sn = np.cos(np.radians(30)), np.sin(np.radians(30)); Tk[:2, :2] = [[c, -sn], [sn, c]]; Tk[:3, 3] = [5, -3, 0.5]
        Tb, _, _ = register(P[HUB] @ Tk[:3, :3].T + Tk[:3, 3], P[HUB]); e = R27.err(np.linalg.inv(Tk), Tb)
        res["K1"] = dict(t_m=e[0], r_deg=e[1], PASS=bool(e[0] <= 0.02 and e[1] <= 0.05)); log("K1", res["K1"])
        # 39.1 pairs, evaluation reference
        A = {}; res["vilens_ate_m"] = {}
        for k in KEYS:
            A[k], res["vilens_ate_m"][k] = ref_frame(k)
        pairs = {}
        for a, b in combinations(KEYS, 2):
            T, ov, T0 = register(P[a], P[b]); Tref = np.linalg.inv(A[b]) @ A[a]
            pairs[(a, b)] = T; et, er = R27.err(Tref, T); e0 = R27.err(Tref, T0)
            res.setdefault("pairs", {})[f"{a}>{b}"] = dict(overlap=ov, t_m=et, r_deg=er, global_t_m=e0[0], global_r_deg=e0[1]); log(a, b, res["pairs"][f"{a}>{b}"])
        get = lambda a, b: pairs[(a, b)] if (a, b) in pairs else np.linalg.inv(pairs[(b, a)])
        # spanning tree into the hub by largest overlap (Prim)
        ov = {frozenset(k.split(">")): v["overlap"] for k, v in res["pairs"].items()}; Tm = {HUB: np.eye(4)}; tree = []
        while len(Tm) < len(KEYS):
            a, b = max(((a, b) for a in Tm for b in KEYS if b not in Tm), key=lambda e_: ov[frozenset(e_)])
            Tm[b] = Tm[a] @ get(b, a); tree.append(f"{b}>{a}")
        res["tree"] = tree
        res["merged_vs_reference"] = {k: dict(zip(("t_m", "r_deg"), R27.err(np.linalg.inv(A[HUB]) @ A[k], Tm[k]))) for k in KEYS}
        # 39.3 cycles
        res["cycles"] = {}
        for a, b, c in combinations(KEYS, 3):
            C = get(c, a) @ get(b, c) @ get(a, b); res["cycles"][f"{a}-{b}-{c}"] = dict(zip(("t_m", "r_deg"), R27.err(np.eye(4), C)))
        # 39.2 in memory vs tiled
        km = np.unique(np.concatenate([transform_keys(sessions[k]["keys"], Tm[k]) for k in KEYS]))
        files = tiled_build(sessions, Tm, out); kt = np.sort(np.concatenate([np.load(f) for f in files]))
        res["K2"] = dict(in_memory=int(len(km)), tiled=int(len(kt)), tiles=len(files), PASS=bool(len(km) == len(kt) and np.array_equal(km, kt)))
        lt = int(max(len(np.load(f, mmap_mode="r")) for f in files)); ls = int(max(len(s_["keys"]) for s_ in sessions.values()))
        res["memory"] = dict(voxels=int(len(km)), in_memory_bytes=int(km.nbytes), largest_tile_voxels=lt, largest_session_voxels=ls,
                             tiled_bytes=8 * (lt + ls), largest_tile_share=lt / len(km), peak_rss_gb_process=rss_gb())
        log("K2", res["K2"], res["memory"])
        # overlap residual: each session against the others, merged
        res["overlap_residual_m"] = {}
        for k in KEYS:
            mine = centres(transform_keys(sessions[k]["keys"], Tm[k])); oth = np.unique(np.concatenate([transform_keys(sessions[j]["keys"], Tm[j]) for j in KEYS if j != k]))
            d = cKDTree(centres(oth)).query(mine, distance_upper_bound=0.5, workers=W)[0]; d = d[np.isfinite(d)]
            res["overlap_residual_m"][k] = dict(median=float(np.median(d)), p90=float(np.percentile(d, 90)), share_in_overlap=float(len(d) / len(mine)))
        # 39.4 coverage, evaluation: survey in the hub frame, thinned to 10 cm
        Gs = survey_10cm(np.linalg.inv(A[HUB])); log("survey 10 cm", len(Gs))
        cov = {}
        for name, keys in [(k, transform_keys(sessions[k]["keys"], Tm[k])) for k in KEYS] + [("merged", km)]:
            d = cKDTree(centres(keys)).query(Gs, distance_upper_bound=0.1, workers=W)[0]; cov[name] = float(np.isfinite(d).mean())
            if name == "merged":
                missed = Gs[~np.isfinite(d)]
        res["recall_10cm"] = cov
        fr, nfree, nseen = frontier(sessions, Tm, km); dm = cKDTree(fr[:, :2]).query(missed[:, :2], workers=W)[0]
        res["frontier"] = dict(cells=int(len(fr)), free=nfree, seen=nseen, missed_survey=int(len(missed)), missed_within_5m=float((dm <= 5).mean()))
        np.save(out / "frontier.npy", fr.astype(np.float32))
        res["PASS"] = bool(res["K1"]["PASS"] and res["K2"]["PASS"] and res["K3"]["PASS"] and res["K3b"]["PASS"])
        (out / "site.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
