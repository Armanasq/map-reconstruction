"""How far can the block bootstrap's error bar be trusted for maps from different sweeps, and does the answer carry over
from one design to the next?

    python -W error -m labs.ch13.replicates OUT_DIR [--smoke]       # resumes where it stopped

Null maps: one method, disjoint sets of sweeps, so no pair has a true difference. Two designs:
  walk     20 maps, sweeps j, j + 20, ... of the whole walk (about 340 each), the maps of labs.ch13.floor
  stretch  40 maps, 50 sweeps each, j + 2000, j + 2040, ..., the maps of the hands-on page
Both are built as in floor.py and scored by squares of 25 m: precision against the whole survey, recall over the survey
within 15 m of the path, at 3, 5 and 10 cm, hits and points kept per 1 m cell. For the walk also the recall with one vote per
5 cm voxel of the survey (Section 12.5).
For every design, metric and threshold, blocks of 5, 10, 20 and 40 m:
  spread   sqrt(2) x the standard deviation of the scores over the maps, the error of a difference between two of them,
           with the 95 % range that a chi-squared variable with (maps - 1) degrees of freedom gives it
  error    the paired block bootstrap's, in closed form, sqrt(sum_b (e_b^A - e_b^B)^2), mean over all pairs
  factor   spread / error, with the range of the spread; false alarms, |z| > 1.96, share of all pairs. They come from the
           same maps and are no second piece of evidence
  inside   share of the variance over the maps that lies inside blocks of that side
Own error of three changes of Section 13.3: map 0 against itself moved by 1 and 2 cm, and against its 2 cm voxels.

Checks, written before the first run of this program:
  A1 known answer. walk 0 and 10 have the point counts, precision and recall of floor.json (1e-5), and its bootstrap errors
     within 5 %; stretch 0 and 10 have the hands-on page's 1,339,214 and 1,339,581 points and 0.8790 and 0.8861.
  K1 the procedure on made-up maps, 400 studies of 20: with independent blocks the 95 % range contains the factor 1 in 90 to
     99 % of them, and where blocks move in groups of four the median factor is 2 within 10 %.
  N4 one factor for all: 1.45, measured for the precision at 5 cm of the walk, lies in the range of every design, metric and
     threshold. The chapter used it as if this held.
Not blind: a separate program had scored the same maps before and given factors from 1.25 to 2.45, so N4 was
expected to fail. This program was written from the definitions above.
Writes replicates.json. SMOKE (--smoke): four maps of the stretch, 0, 10, 20 and 30, no walk.
"""
import json, sys, time
from multiprocessing import Pool, get_context
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import chi2
from recon3d import spires as S
from recon3d.pcd import read_pcd
from recon3d.runrec import RunRecord
from labs.ch12.evaluate import sweeps

ROOT = Path(__file__).resolve().parents[2]
TAUS, SIDES, TILE, MARGIN, THREADS = (0.03, 0.05, 0.10), (5, 10, 20, 40), 25, 0.12, 8


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


# ---- what is judged: hits h and points n, one row per map, one column per 1 m cell at column x, row y

def judge(h, n, x, y):
    m = len(h); score = h.sum(1) / n.sum(1); a, b = np.triu_indices(m, 1); d = np.abs(score[a] - score[b])
    sd = score.std(ddof=1) * np.sqrt(2); lo, hi = np.sqrt((m - 1) / chi2.ppf([0.975, 0.025], m - 1))
    out = dict(maps=m, mean=float(score.mean()), spread=float(sd), spread_range=[float(sd * lo), float(sd * hi)],
               mde=float(2.8 * sd), mde_range=[float(2.8 * sd * lo), float(2.8 * sd * hi)], blocks={})
    mean = score.mean(); c = (h - mean * n) / n.sum(1, keepdims=True); c = c - c.mean(0); total = (c.sum(1) ** 2).sum()
    for s in SIDES:
        _, i = np.unique(np.floor_divide(x, s) * 100_000 + np.floor_divide(y, s), return_inverse=True); k = i.max() + 1
        add = lambda v: np.stack([np.bincount(i, r, k) for r in v])
        e = add((h - score[:, None] * n) / n.sum(1, keepdims=True)); g = e @ e.T; q = np.diag(g)
        se = np.sqrt(np.maximum(q[a] + q[b] - 2 * g[a, b], 0)); f = sd / se.mean()
        out["blocks"][str(s)] = dict(blocks=int(k), error=float(se.mean()), factor=float(f), factor_range=[float(f * lo), float(f * hi)],
                                     false_alarms=float(np.mean(d > 1.96 * se)), inside=float((add(c) ** 2).sum() / total))
    return out


def known_answers(studies=400, maps=20):
    """K1: equal maps of 256 blocks of 10 m, noise independent from block to block or shared by groups of four."""
    rng = np.random.default_rng(13); x, y = (v.ravel() * 10 for v in np.meshgrid(np.arange(16), np.arange(16)))
    n = np.full((maps, 256), 1000.0); res = {}
    for name, group in (("independent", np.arange(256)), ("groups of four", np.arange(256) // 4)):
        f = [judge(n * (0.8 + 0.05 * rng.normal(size=(maps, 256))[:, group]), n, x, y)["blocks"]["10"] for _ in range(studies)]
        res[name] = dict(median_factor=float(np.median([v["factor"] for v in f])),
                         range_contains_1=float(np.mean([v["factor_range"][0] <= 1 <= v["factor_range"][1] for v in f])))
    res["PASS"] = bool(0.90 <= res["independent"]["range_contains_1"] <= 0.99 and abs(res["groups of four"]["median_factor"] / 2 - 1) < 0.1)
    return res


# ---- maps and scores

def tile_index(p, org):
    """Order that sorts the points into tiles, and for each tile its rows."""
    kx, ky = (np.floor((p[:, i] - np.float64(org[i])) / TILE).astype(np.int32) for i in (0, 1)); key = (kx + 1000) * 10_000 + ky + 1000; del kx, ky
    o = np.argsort(key, kind="stable"); u, first = np.unique(key[o], return_index=True)
    return o, np.c_[u, first, np.r_[first[1:], len(key)]]


def save(f, p, rows, **more):
    np.save(f"{f}.rows.npy", rows); [np.save(f"{f}.{k}.npy", v) for k, v in more.items()]; np.save(f"{f}.npy", p)      # the points last


def load(f):
    return np.load(f"{f}.npy", mmap_mode="r"), {int(k): slice(int(a), int(b)) for k, a, b in np.load(f"{f}.rows.npy")}


def survey(work):
    if not (work / "survey.npy").exists():
        a = read_pcd(S.tls_path("kb04")); G = np.empty((len(a), 3), np.float32)
        for i, k in enumerate("xyz"):
            G[:, i] = a[k]
        del a
        ts, T = S.tum(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); path = cKDTree(S.interp(ts, T, np.arange(ts[0], ts[-1], 0.5))[:, :3, 3])
        near = np.concatenate([path.query(G[i:i + 4_000_000], distance_upper_bound=15, workers=THREADS)[0] < 15 for i in range(0, len(G), 4_000_000)])
        org = np.array([G[near, i].min() for i in (0, 1)], float); box = np.stack([G.min(0), G.max(0)])
        o, rows = tile_index(G, org); near = near[o]; save(work / "survey", G[o], rows, near=near, org=org, box=box)
    G, rows = load(work / "survey"); more = [np.load(work / f"survey.{k}.npy") for k in ("near", "org", "box")]
    return G, rows, *more


def build(work, name, idx, box, org):
    """floor.build on the sweeps idx, kept as float32 and sorted into tiles. Walk 0 also as the three changed copies."""
    if (work / f"{name}.npy").exists():
        return
    import open3d as o3d
    with Pool(6) as pool:
        M = np.concatenate(pool.map(sweeps, [c.tolist() for c in np.array_split(idx, 24) if len(c)]))
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(M)); del M
    whole = pc.crop(o3d.geometry.AxisAlignedBoundingBox(*box.astype(float))); pc = whole.voxel_down_sample(voxel_size=0.01)
    todo = {name: np.asarray(pc.points)}
    if name == "walk00":
        todo = {"own_moved_1cm": todo[name] + [0.01, 0, 0], "own_moved_2cm": todo[name] + [0.02, 0, 0],
                "own_voxels_2cm": np.asarray(whole.voxel_down_sample(voxel_size=0.02).points), **todo}
    for k, p in todo.items():
        p = p.astype(np.float32); o, rows = tile_index(p, org); save(work / k, p[o], rows)
    log(name, f"{len(todo[name]):,} points")


def built(*a):
    """build in a process of its own, so that its memory is free again before the next map."""
    p = get_context("spawn").Process(target=build, args=a); p.start(); p.join()
    if p.exitcode:
        raise RuntimeError(f"building {a[1]} ended with {p.exitcode}")


def around(P, rows, key, org):
    """The points of a tile and of a margin around it."""
    lo = org + TILE * np.array([key // 10_000 - 1000, key % 10_000 - 1000]) - MARGIN; hi = lo + TILE + 2 * MARGIN; got = []
    for q in [key + 10_000 * i + j for i in (-1, 0, 1) for j in (-1, 0, 1)]:
        if q in rows:
            p = np.asarray(P[rows[q]]); got.append(p[np.all((p[:, :2] >= lo) & (p[:, :2] <= hi), 1)])
    return np.concatenate(got).astype(float) if got else np.zeros((0, 3))


def hits(p, other):
    d = cKDTree(other).query(p, distance_upper_bound=MARGIN, workers=THREADS)[0] if len(other) else np.full(len(p), np.inf)
    return np.stack([np.ones(len(p))] + [d < t for t in TAUS])


def score(work, names, folder, G, rows, near, org, voxel_votes):
    """Per tile a file: counts[map, precision or recall, (points, hits at 3 taus), 625 cells], votes[map, (voxels, share found)]."""
    folder.mkdir(exist_ok=True); maps = [load(work / k) for k in names]; tiles = sorted(set(rows).union(*(r for _, r in maps)))
    for key in tiles:
        f = folder / f"{key}.npz"
        if f.exists():
            continue
        lo = org + TILE * np.array([key // 10_000 - 1000, key % 10_000 - 1000])
        cell = lambda p: np.clip(np.floor(p[:, :2] - lo), 0, TILE - 1).astype(int) @ [TILE, 1]
        out = np.zeros((len(maps), 2, 4, TILE * TILE)); votes = np.zeros((len(maps), 2)); s = around(G, rows, key, org); own = None
        tree = cKDTree(s) if len(s) else None; del s
        if key in rows:
            own = np.asarray(G[rows[key]])[near[rows[key]]].astype(float); at = cell(own)
            if voxel_votes and len(own):
                v = np.floor(own / 0.05).astype(np.int64) + 100_000
                _, v, size = np.unique((v[:, 0] * 400_000 + v[:, 1]) * 400_000 + v[:, 2], return_inverse=True, return_counts=True)
        for i, (P, r) in enumerate(maps):
            if key in r:
                p = np.asarray(P[r[key]]).astype(float); c = cell(p)
                d = tree.query(p, distance_upper_bound=MARGIN, workers=THREADS)[0] if tree else np.full(len(p), np.inf)
                out[i, 0] = [np.bincount(c, w, TILE * TILE) for w in [np.ones(len(p))] + [d < t for t in TAUS]]
            if own is not None and len(own):
                h = hits(own, around(P, r, key, org)); out[i, 1] = [np.bincount(at, w, TILE * TILE) for w in h]
                if voxel_votes:
                    votes[i] = len(size), (np.bincount(v, h[2], len(size)) / size).sum()
        tmp = folder / f"tmp_{key}.npz"; np.savez(tmp, counts=out, votes=votes); tmp.rename(f); log(folder.name, key)
    got = [np.load(folder / f"{k}.npz") for k in tiles]; C = np.concatenate([g["counts"] for g in got], 3); votes = sum(g["votes"] for g in got)
    i, j = np.divmod(np.arange(TILE * TILE), TILE); t = np.array(tiles)
    x = ((t // 10_000 - 1000)[:, None] * TILE + i).ravel(); y = ((t % 10_000 - 1000)[:, None] * TILE + j).ravel(); used = C.sum((0, 1, 2)) > 0
    return C[..., used], x[used], y[used], votes


def main(out, smoke):
    work = Path(out) / "work"; out = Path(out) / ("smoke" if smoke else "full"); work.mkdir(parents=True, exist_ok=True)
    traj = S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"; ts, T = S.tum(traj); t = S.Sweeps("kb04").t
    cov = np.nonzero(np.isfinite(S.interp(ts, T, t)[:, 0, 0]) & np.isfinite(S.interp(ts, T, t + 0.1)[:, 0, 0]))[0]
    designs = {"stretch": {j: np.arange(2000, 4000, 40) + j for j in ((0, 10, 20, 30) if smoke else range(40))}}
    if not smoke:
        designs["walk"] = {j: cov[j::20] for j in range(20)}
    with RunRecord(out, dict(designs={k: len(v) for k, v in designs.items()}, taus=TAUS, sides=SIDES),
                   [S.tls_path("kb04"), traj, S.seq_dir("kb04") / "raw/lidar-clouds.zip"]) as rec:
        res = dict(K1=known_answers(), designs={}); A1 = {}; G, rows, near, org, box = survey(work)
        for name, sets in designs.items():
            names = [f"{name}{j:02d}" for j in sets]; [built(work, k, i, box, org) for k, i in zip(names, sets.values())]
            C, x, y, votes = score(work, names, work / f"cells_{name}_{len(sets)}", G, rows, near, org, name == "walk")
            r = res["designs"][name] = dict(sweeps=[len(v) for v in sets.values()], points=[int(v) for v in C[:, 0, 0].sum(1)])
            for w, metric in enumerate(("precision", "recall")):
                r[metric] = {f"{tau:g}": dict(scores=(C[:, w, z].sum(1) / C[:, w, 0].sum(1)).tolist(), **judge(C[:, w, z], C[:, w, 0], x, y))
                             for z, tau in enumerate(TAUS, 1)}
            a, b = 0, list(sets).index(10); p = [r["precision"]["0.05"]["scores"][i] for i in (a, b)]
            pair = lambda w: judge(C[[a, b], w, 2], C[[a, b], w, 0], x, y)["blocks"]
            if name == "walk":
                r["recall_one_vote_per_5cm_survey_voxel"] = (votes[:, 1] / votes[:, 0]).tolist()
                lab = json.loads((ROOT / "results/ch13/floor/full/floor.json").read_text()); q = [r["recall"]["0.05"]["scores"][i] for i in (a, b)]
                gap = max(abs(u - lab[m][k]) for m, u, k in zip("ABAB", p + q, ("precision",) * 2 + ("recall",) * 2))
                err = {f"{k} {s} m": pair(w)[s]["error"] / lab["by_block"][s][f"se_{k}_diff"] for w, k in enumerate(("precision", "recall")) for s in ("5", "10", "20")}
                A1[name] = dict(largest_gap=gap, error_ratio=err, PASS=bool(gap < 1e-5 and [r["points"][i] for i in (a, b)] == [lab["points_A"], lab["points_B"]]
                                                                         and all(abs(v - 1) < 0.05 for v in err.values())))
                own = ["own_moved_1cm", "own_moved_2cm", "own_voxels_2cm"]
                D, x, y, _ = score(work, ["walk00"] + own, work / "cells_own", G, rows, near, org, False); res["own"] = {}
                for i, k in enumerate(own, 1):
                    j = judge(D[[0, i], 0, 2], D[[0, i], 0, 0], x, y)["blocks"]; s = D[:, 0, 2].sum(1) / D[:, 0, 0].sum(1)
                    res["own"][k] = dict(effect=float(s[i] - s[0]), **{f"error_{v}m": j[v]["error"] for v in ("10", "40")}, mde=2.8 * j["10"]["error"])
            else:
                A1[name] = dict(points=[r["points"][i] for i in (a, b)], precision=p, error=pair(0)["10"]["error"],
                                PASS=bool([r["points"][i] for i in (a, b)] == [1_339_214, 1_339_581] and np.allclose(p, [0.8790, 0.8861], atol=6e-5)))
        res["A1"] = dict(**A1, PASS=all(v["PASS"] for v in A1.values()))
        at10 = {f"{d} {m} {tau}": v["blocks"]["10"] for d, r in res["designs"].items() for m in ("precision", "recall") for tau, v in r[m].items()}
        off = sorted(k for k, v in at10.items() if not v["factor_range"][0] <= 1.45 <= v["factor_range"][1])
        if not smoke:
            res["N4"] = dict(designs=len(at10), without_1_45=off, PASS=not off)
        rec.extra["PASS"] = bool(res["A1"]["PASS"] and res["K1"]["PASS"])
        (out / "replicates.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("A1", "K1", "N4", "own") if k in res}, indent=1))
    for k, v in at10.items():
        print(f"{k:26s} spread {v['factor'] * v['error']:.6f}  10 m error {v['error']:.6f}  factor {v['factor']:.2f} ({v['factor_range'][0]:.2f} to {v['factor_range'][1]:.2f})  "
              f"false alarms {v['false_alarms']:.1%}  inside 10 m {v['inside']:.2f}")


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
