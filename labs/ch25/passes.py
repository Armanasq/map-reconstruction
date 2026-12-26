"""Chapter 25 lab: a likelihood of the first echoes that is solved by counting, on Keble College 04.

    SPIRES_ROOT=<dataset root> python -W error -m labs.ch25.passes RUNS_DIR --room | --curtain | --smoke | --region N

Model. The surface is Chapter 18's fused mesh with fading weights, cut into elements, one plane per 5 cm voxel. An element stops a beam that
meets it with probability p. A beam that meets elements 1, 2, ... returns its first echo from element k with probability
p_k (1 - p_1) ... (1 - p_(k-1)), and from none of them with the product of all (1 - p). These add up to one. Over all beams the likelihood is
the product of p^h (1 - p)^m over the elements, h beams that ended there and m that went through, so its maximum is h / (h + m).
What this leaves out: backscatter and transmittance are not told apart, an absent element and one that never answers are the same, and beams
without any echo are not counted, because the recording does not say why an echo is missing.

Rule. An element stays if 0.85 h >= 0.4 m, OctoMap's published log-odds, so if at least 32 % of the beams stopped. A triangle also needs 10
updates in every voxel that carries it, the published VDBFusion setting. Neither number was taken from this data set or its survey.

Arms. plain (equal weights, no rule); count (fading weights, at least 10 updates: the strongest simple rival); model (count and the rule).
On every 16th, every 4th and every sweep.

Checks, written before the first run:
 K1 (known truth, --room) room of 10 x 8 x 3 m, 2 cm noise, sensor walking through it, 6 people walking: at least 99 % of the mesh area more than
    15 cm from every wall is removed by the rule alone, and at least 99 % of the area within 5 cm of a wall stays
 K2 (known truth, --room) a curtain that lets 60 % of the beams through reads p = 0.4 within 0.03 (median of elements with 100 beams)
 R1 (independent record) --smoke: count scores .928322 / .920435 on the block (-4, 0), as an earlier program of ours did (not published), within 1e-5.
    --region 1: the curves agree with results/ch18/weights/full/report.json within .003 at the least counts both have
 A1 first echoes read = returns that are neither copies nor later echoes, counted a second time per chunk; hits <= beams
 A2 no warning, every score finite
Smallest effect that can be told: about 1.2 to 1.7 points of F1 on region 1 (2.8 standard errors of 0.44 to 0.6, blocks of 10 m).
Prediction: model - count on region 1, all sweeps: +0.5 points of F1 (-0.5 to +2), precision up by at most .02, recall down by at most .01.
If the difference is below two standard errors the chapter says that the passes add nothing measurable to the count.

History. First run of --room: K1 failed, 98.8 % of the false area removed. 99.2 % of what is left was met by fewer than 3 beams, mostly by none
(diag_room.py): slivers that nothing speaks for or against, which the rule keeps as written. K1 stays failed and the rule is unchanged. K2 failed by its
code, which asked for more than 100 elements and had 52; the median, 0.387, is within the limit. Added before the next run:
 K2b (--curtain) the same curtain with 4,000,000 beams aimed at it, nobody walking: median 0.4 within 0.03 over more than 1,000 elements with
     100 beams, and the 95 % intervals hold 0.4 for at least 90 % of them. Passed: 0.399, 94.9 % of 2,021 elements
First run of --smoke: R1 failed, .928389 / .920417. The sample points were drawn with another seed (diag_repro.py): with the earlier program's seed
the scores equal its own in every digit. The seed is now the same. On that block, whose survey had been seen before, model - count was +0.60 (0.35).
Decision, written before any region was scored: the passes improve on the count if model - count at 10 updates, on every sweep, is above two
standard errors in region 1 and in region 2 (the two densest blocks of 50 m that do not overlap). In one region only, the chapter says so.
Outcome: +0.74 (0.14) and +0.67 (0.15), so the passes improve on the count, by less than one point. The prediction held.
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import passes as Q
from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord
from recon3d.tsdf import mesh
import labs.ch15.accumulate as A
import labs.ch16.surfaces as M
import labs.ch18.fusion as F
import labs.ch18.weights as W
import labs.ch20.obs as O
import labs.ch25.scores as C
from labs.ch13.floor import blocks

G = O.G; EVERY = (16, 4, 1); SHARES = (0.05, 0.1, 0.2, 0.5); WORKERS = int(os.environ.get("PASSES_WORKERS", 1)); TEN = int(np.nonzero(C.LEAST == 10)[0][0])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- the room
def cast(o, u, t, walkers, rng):
    """First hit of rays from o in directions u at times t in the room: distance, and what was hit (0 wall, 1 curtain, 2 person)."""
    lo, hi = np.array([0, 0, 0.0]), np.array([10, 8, 3.0])
    with np.errstate(divide="ignore"):
        r = np.where(u > 0, (hi - o) / u, (lo - o) / u).min(1)
    what = np.zeros(len(o), int); s = np.where(np.abs(u[:, 0]) > 1e-9, (7.0 - o[:, 0]) / np.where(np.abs(u[:, 0]) > 1e-9, u[:, 0], 1), -1); y = o[:, 1] + s * u[:, 1]
    c = (s > 0) & (s < r) & (y > 5) & (y < 7) & (rng.random(len(o)) < 0.4); r[c], what[c] = s[c], 1
    for c0, v in walkers:
        d = o[:, :2] - (np.abs((c0 + v * t[:, None] - [1, 1]) % (2 * np.array([5.0, 6.0])) - [5.0, 6.0]) + [1, 1]); a = (u[:, :2] ** 2).sum(1); b = (d * u[:, :2]).sum(1); q = b * b - a * ((d ** 2).sum(1) - 0.09)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(q > 0, (-b - np.sqrt(np.maximum(q, 0))) / a, -1); z = o[:, 2] + s * u[:, 2]
        h = (s > 0.05) & (s < r) & (z < 1.8); r[h], what[h] = s[h], 2
    return r, what


def room(keep_all=False):
    rng = np.random.default_rng(25); n = 400; el, az = np.radians(np.linspace(-52, 52, 64)), np.radians(np.arange(0, 360, 1.2)); el, az = (x.ravel() for x in np.meshgrid(el, az))
    u = np.tile(np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], (n, 1)); t = np.repeat(np.arange(n) * 0.25, len(el)); f = t / t.max()
    o = np.c_[1.5 + 4 * f, 4 + 2.5 * np.sin(2 * np.pi * f), np.full(len(t), 1.4)]; walkers = [(rng.uniform(1, 6, 2), rng.normal(0, 0.8, 2)) for _ in range(6)]
    r, what = cast(o, u, t, walkers, rng); keep = r > 0.5; o, u, r, what = o[keep], u[keep], r[keep], what[keep]; p = o + (r + rng.normal(0, 0.02, len(r)))[:, None] * u
    key, maps, n_up = C.fields(o, p, np.array([-20, -20]), np.array([220, 180])); v, f = mesh(key, *maps["fade"], np.array([-10, -10]), np.array([210, 170]), F.V, F.TRUNC)
    k, c, nrm, of = Q.elements(v, f, F.V); h, m = Q.count(o, p, k, c, nrm); ok = Q.stays(h, m)[of]
    a, b, d = (v[f[:, j]] for j in range(3)); area = 0.5 * np.linalg.norm(np.cross(b - a, d - a), axis=1); x = (a + b + d) / 3
    wall = np.minimum(x, [10, 8, 3] - x).min(1); wall = np.abs(wall); cur = (np.abs(x[:, 0] - 7) < 0.05) & (x[:, 1] > 5.1) & (x[:, 1] < 6.9) & (x[:, 2] > 0.1) & (x[:, 2] < 2.9); near = (np.abs(x[:, 0] - 7) < 0.2) & (x[:, 1] > 4.8) & (x[:, 1] < 7.2)
    good, bad = wall < 0.05, (wall > 0.15) & ~near; e = np.unique(of[cur]); e = e[(h + m)[e] >= 100]; p_cur = float(np.median(Q.stops(h, m)[e]))
    res = dict(beams=len(r), on_people=int((what == 2).sum()), hits=int(h.sum()), elements=len(k), ghost_m2=float(area[bad].sum()), wall_m2=float(area[good].sum()), ghost_removed=float(area[bad & ~ok].sum() / area[bad].sum()),
               wall_kept=float(area[good & ok].sum() / area[good].sum()), curtain=p_cur, curtain_elements=len(e))
    ten = W.carried_by(v, f, key, n_up) >= 10; res["ghost_removed_by_count"] = float(area[bad & ~ten].sum() / area[bad].sum()); res["wall_kept_by_count"] = float(area[good & ten].sum() / area[good].sum())
    res["K1"] = bool(res["ghost_removed"] >= 0.99 and res["wall_kept"] >= 0.99); res["K2"] = bool(abs(p_cur - 0.4) <= 0.03 and len(e) > 100); res["PASS"] = res["K1"] and res["K2"]
    return (res, locals()) if keep_all else res


def curtain():
    """K2b."""
    rng = np.random.default_rng(26); n = 4_000_000; o = np.c_[rng.uniform(1, 5, n), rng.uniform(2, 7.5, n), rng.uniform(1.2, 1.6, n)]; q = np.c_[np.full(n, 7.0), rng.uniform(4.9, 7.1, n), rng.uniform(0, 3, n)]
    u = q - o; u /= np.linalg.norm(u, axis=1)[:, None]; r, what = cast(o, u, np.zeros(n), [], rng); p = o + (r + rng.normal(0, 0.02, n))[:, None] * u
    key, maps, _ = C.fields(o, p, np.array([-20, -20]), np.array([220, 180])); v, f = mesh(key, *maps["fade"], np.array([-10, -10]), np.array([210, 170]), F.V, F.TRUNC); k, c, nrm, _ = Q.elements(v, f, F.V); h, m = Q.count(o, p, k, c, nrm)
    e = (np.abs(c[:, 0] - 7) < 0.05) & (c[:, 1] > 5.1) & (c[:, 1] < 6.9) & (c[:, 2] > 0.1) & (c[:, 2] < 2.9) & (h + m >= 100); med = float(np.median(Q.stops(h, m)[e])); a, b = Q.interval(h[e], m[e]); inside = float(((a <= .4) & (.4 <= b)).mean())
    return dict(elements=int(e.sum()), median=med, inside=inside, stopped=float((what == 1).sum() / ((q[:, 1] > 5) & (q[:, 1] < 7)).sum()), PASS=bool(e.sum() > 1000 and abs(med - .4) <= .03 and inside >= .9))


# ---------------------------------------------------------------- the walk
def read(runs, lo, hi):
    """Returns of the region with a halo, for the fusion; and every first echo whose beam crosses the region: ends, origins, sweeps."""
    files = sorted((Path(runs) / "ch20/obs/full/chunks").glob("*.npz")); box = np.array([lo, hi])
    def one(f):
        z = np.load(f); P, g, fl = z["P"], z["G"], z["F"]; o = z["O"][g]; s = z["S"][g]; first = (fl & 3) == 0; d = P[:, :2] - o[:, :2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.sort((box[:, None] - o[None, :, :2]) / d[None], 0)
        cross = first & (np.nan_to_num(t[0], nan=-np.inf).max(1) < 1.2) & (np.nan_to_num(t[1], nan=np.inf).min(1) > 0) & (np.nan_to_num(t[0], nan=-np.inf).max(1) < np.nan_to_num(t[1], nan=np.inf).min(1))
        own = ((fl & 1) == 0) & np.all((P[:, :2] >= lo - F.HALO) & (P[:, :2] < hi + F.HALO), 1); pick = lambda m: (P[m].astype(np.float32), o[m].astype(np.float32), s[m].astype(np.int16))
        return pick(own), pick(cross), int(first.sum()), len(fl) - int(np.count_nonzero(fl & 3))
    with ThreadPoolExecutor(6) as ex:
        r = list(ex.map(one, files))
    cat = lambda j: tuple(np.concatenate([x[j][i] for x in r]) for i in range(3)); return cat(0), cat(1), sum(x[2] for x in r), sum(x[3] for x in r)


def survey(squares, side):
    """Survey, evaluation only: what C.score needs, as Chapter 20 prepares it."""
    lo, hi = np.array(squares).min(0) * M.TILE - F.HALO, (np.array(squares).max(0) + 1) * M.TILE + F.HALO; X = xyz(read_pcd(S.tls_path("kb04"))).astype(np.float64); X = X[np.all((X[:, :2] >= lo - 1) & (X[:, :2] < hi + 1), 1)]
    path = S.interp(A.TS, A.TT, np.arange(A.TS[0], A.TS[-1], 0.5))[:, :3, 3]; path = path[np.isfinite(path[:, 0])]; near = cKDTree(path).query(X, distance_upper_bound=15, workers=8)[0] < 15; q = np.floor(X[:, :2] / M.TILE).astype(np.int64)
    G.update(survey=X, tree=cKDTree(X), side=side, org=(lo - 10.0) if side == C.BLOCK_M else np.array(squares[0]) * M.TILE); G["near"] = {s: np.nonzero(near & np.all(q == s, 1))[0] for s in squares}; G["near_blk"] = {s: blocks(X[G["near"][s]], side, G["org"]) for s in squares}


def square(sq, returns, beams, every):
    """One square from every n-th sweep: tables of the arms."""
    seed_sq = tuple(np.int64(x) for x in sq); P, o, s = returns; m = (s % every == 0) & np.all((P[:, :2] >= np.array(sq) * M.TILE - F.HALO) & (P[:, :2] < (np.array(sq) + 1) * M.TILE + F.HALO), 1); t0 = time.time()
    lo_k = np.round(np.array(sq) * M.TILE / F.V).astype(np.int64); hi_k = lo_k + int(round(M.TILE / F.V)); key, maps, n = C.fields(o[m].astype(float), P[m].astype(float), lo_k - 1, hi_k + 1); T = {}
    v, f = F.mesh(key, *maps["equal"], lo_k, hi_k); T["plain"] = C.score(v, f, W.carried_by(v, f, key, n), sq, C.seed(("real", "mean", 1, 0), seed_sq))[0]
    v, f = F.mesh(key, *maps["fade"], lo_k, hi_k); c = W.carried_by(v, f, key, n); t1 = time.time(); k, mid, nrm, of = Q.elements(v, f, F.V); h = np.zeros(len(k), np.int64); q = h.copy(); B, bo, bs = beams; used = 0
    for i in range(0, len(B), 10_000_000):
        w = bs[i:i + 10_000_000] % every == 0; a, b = Q.count(bo[i:i + 10_000_000][w], B[i:i + 10_000_000][w], k, mid, nrm); h += a; q += b; used += int(w.sum())
    t2 = time.time(); stop = Q.stops(h, q); masks = dict(count=np.ones(len(k), bool), model=Q.stays(h, q), **({f"stop {x}": ~(stop < x) for x in SHARES} if every == 1 else {}))
    for a, ok in masks.items():
        T[a] = C.score(v, f, np.where(ok[of], c, 0), sq, C.seed(("real", "fade", 1, 0), seed_sq))[0]
    info = dict(square=[int(x) for x in sq], every=every, returns=int(m.sum()), beams=used, elements=len(k), hits=int(h.sum()), passes=int(q.sum()), loglik=Q.loglik(np.nan_to_num(stop, nan=0.5), h, q), kept=float(masks["model"].mean()), unseen=float(np.isnan(stop).mean()), stop_quantiles=np.nanquantile(stop, [.05, .25, .5, .75, .95]).tolist(),
                seconds=dict(fusion=round(t1 - t0, 1), counting=round(t2 - t1, 1), scores=round(time.time() - t2, 1))); log(info); return T, info


def _job(a):
    return square(a[0], *SHARED, a[1])


def in_parallel(squares, ret, beams, every):
    """The squares, WORKERS at a time; the returns are shared with the workers, not copied."""
    global SHARED
    SHARED = (ret, beams); n = min(WORKERS, len(squares))
    if n < 2:
        return [square(q, ret, beams, every) for q in squares]
    with ProcessPoolExecutor(n, mp_context=get_context("fork")) as ex:
        return list(ex.map(_job, [(q, every) for q in squares]))


def walk(runs, name, squares, side):
    out = Path(runs) / "ch25/passes" / name; out.mkdir(parents=True, exist_ok=True); t0 = time.time(); A.init()
    with RunRecord(out, dict(name=name, every=EVERY, shares=SHARES, hit=Q.HIT_WEIGHT, miss=Q.MISS_WEIGHT, least=C.LEAST.tolist()), [S.tls_path("kb04"), Path(runs) / "ch20/obs/full/export.json"]) as rec:
        lo, hi = np.array(squares).min(0) * M.TILE, (np.array(squares).max(0) + 1) * M.TILE; ret, beams, first, again = read(runs, lo, hi); log("read", len(ret[0]), "returns,", len(beams[0]), "beams of", first, round(time.time() - t0), "s"); survey(squares, side)
        res = dict(first_echoes=[first, again], beams=len(beams[0]), squares=[], arms={}, differences={}); Tt = {}
        for e in EVERY:
            parts = in_parallel(squares, ret, beams, e); res["squares"] += [i for _, i in parts]
            for a in parts[0][0]:
                T = Tt[a, e] = C.add([t[a] for t, _ in parts]); p, r, f1 = C.rates(T); res["arms"][f"{a} {e}"] = dict(precision=p.tolist(), recall=r.tolist(), F1=f1.tolist()); np.savez(out / f"{a.replace(' ', '_')}_{e}.npz", **T)
            res["differences"][str(e)] = {f"model - count, m = {m}": C.gain(Tt["model", e], j, Tt["count", e], j) for j, m in enumerate(C.LEAST.tolist()) if m <= 20}
        p, r = (res["arms"]["count 1"][q] for q in ("precision", "recall")); ref = json.loads((C.RESULTS / "ch18/weights/full/report.json").read_text())
        if name == "smoke":
            res["R1"] = bool(abs(p[TEN] - .928322) < 1e-5 and abs(r[TEN] - .920435) < 1e-5)
        elif name == "region1":
            both = [(j, ref["least"].index(m)) for j, m in enumerate(C.LEAST.tolist()) if m in ref["least"]]; res["R1"] = bool(max(max(abs(p[j] - ref["curves"]["fade"]["precision"][i]), abs(r[j] - ref["curves"]["fade"]["recall"][i])) for j, i in both) <= .003)
        res["A1"] = bool(first == again and all(i["hits"] <= i["beams"] for i in res["squares"])); res["A2"] = bool(all(np.isfinite(x["F1"]).all() for x in res["arms"].values())); res["PASS"] = bool(all(res.get(c, True) for c in ("R1", "A1", "A2"))); res["seconds"] = round(time.time() - t0, 1); rec.extra["PASS"] = res["PASS"]
        (out / "passes.json").write_text(json.dumps(res, indent=1))
    print(name, "PASS" if res["PASS"] else "FAIL", {c: res.get(c) for c in ("R1", "A1", "A2")}, res["seconds"], "s")
    for a, x in res["arms"].items():
        for j in ([0, TEN]):
            print(f"{a:10s} m = {C.LEAST[j]:2d}  precision {x['precision'][j]:.4f} recall {x['recall'][j]:.4f} F1 {x['F1'][j]:.2f}")
    for e, d in res["differences"].items():
        print("every", e, {k[-6:]: f"{x[0]:+.2f} ({x[1]:.2f})" for k, x in d.items()})


if __name__ == "__main__":
    runs, a = sys.argv[1], sys.argv[2:]
    if "--room" in a:
        r = room(); out = Path(runs) / "ch25/passes/room"; out.mkdir(parents=True, exist_ok=True); (out / "room.json").write_text(json.dumps(r, indent=1)); print("room", "PASS" if r["PASS"] else "FAIL", json.dumps(r, indent=1))
    elif "--curtain" in a:
        r = curtain(); out = Path(runs) / "ch25/passes/curtain"; out.mkdir(parents=True, exist_ok=True); (out / "curtain.json").write_text(json.dumps(r, indent=1)); print("curtain", "PASS" if r["PASS"] else "FAIL", r); sys.exit(0 if r["PASS"] else 1)
    elif "--smoke" in a:
        M.TILE = C.SMOKE_M; walk(runs, "smoke", [(-4, 0)], C.SMOKE_BLOCK_M)
    else:
        n = int(a[a.index("--region") + 1]); walk(runs, f"region{n}", C.four_squares(O.counts(Path(runs) / "ch20/obs/full/chunks"), n), C.BLOCK_M)
