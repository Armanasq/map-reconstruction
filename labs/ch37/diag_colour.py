"""What the difference from the survey's colours can show (Sections 37.1 and 37.5).

    python -W error -m labs.ch37.diag_colour OUT_DIR views --cells DIR [--smoke] [--budget SECONDS]
    python -W error -m labs.ch37.diag_colour OUT_DIR survey [--smoke]
    python -W error -m labs.ch37.diag_colour OUT_DIR score [--smoke]

The map, images, visibility rules and the score (gain and offset fitted on one half of the 10 m blocks, judged on the other) are those of
diag_cell.py. DIR holds that program's output, with the first six views of every point (views_part.npz); `views` finds the six nearest
ones, stops after its budget and goes on from there when called again. The survey is used for evaluation only.

An outside check of the chapter had raised these questions, with numbers from 528,245 points for Q1, Q5 and from two stretches of 60 s for Q2.
Rules, written before the first run of this program:
 S0 bookkeeping, or nothing below is used: as many points get a colour under each rule as in diag_cell's record, and the medians of the
    score (first six views) lie within 0.15 levels of it (the halves are drawn anew).
 S1 known answers: colours shuffled between points correlate with the survey by less than 0.01 in each channel, and the survey's own colours,
    scored as if they were ours, leave less than 0.001 levels.
 Q1 trivial answers: one colour for all points (the median of the survey on the other half), and the colours of the cells shuffled. A
    colouring beats one of them if the difference of the medians is below zero by more than 3 standard errors (bootstrap over blocks).
 Q2 which six views: the first six in time, as published, or the six nearest. The gain of the 4 x 4 cells over no test does not depend on that choice
    if it is, with the nearest six, below zero by more than 3 standard errors and at least half as large as with the first six.
 Q3 vignetting: each view divided by V(theta) of Section 7.5 (its printed values at 30, 45 and 60 deg, held constant beyond 62 deg). It
    helps if the median falls by more than 3 standard errors.
 Q4 one point's own evidence: the spread of a point is the median distance of its views (at least 4) from their median colour. The fifth of the
    points with the largest spread should be further from the survey than the rest by more than 3 standard errors at the median.
 Q5 the longer gap: diag_cell's C3 kept points whose two views lie equally far apart with and without a test. Where both settings compare the same two
    images the difference is zero by construction. Without those points, the rule of C3 again: the gap explains the difference if the medians
    of the two settings are within 3 standard errors of each other.
SMOKE (--smoke): the 60 s of colour.py's smoke run.

First smoke run: S0 failed. The counts agree exactly, the median without a test is off by 0.20 levels. Cause test, rule written before it ran:
 H_halves: the difference comes from the halves being drawn anew. Supported if (i) the score without halves (gain and offset of the cells, fitted
 on all points, for both settings, as published) gives diag_cell's record to 0.01 levels, and (ii) the recorded medians of all three rules lie within the
 range of 20 other divisions into halves. S0 stays failed where it failed; the results below are used if H_halves is supported.

Changed after the smoke runs: `views` computed all views again for all rules, which would have taken three hours. It now takes the first six from
diag_cell's run and leaves out the nearest six of the corrected rule. The first smoke run, by the old way, is kept as smoke_1.
The first full `score` ran out of its 4 GB in Q5. Q5 now goes through the points in pieces; the smoke run was repeated and gives the same numbers.
The next two were too slow for the 900 s of one run, because the bootstrap multiplied integers; it now multiplies whole numbers as floats. `score` now stops after each of three parts (Q1 and Q2, Q3 and Q4, Q5) with exit code 3 and goes on
when called again. The smoke run was repeated and gives the same numbers again.
"""
import argparse, io, json, os, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.spatial import cKDTree

from labs.ch37 import colour as CO, diag_cell as DC
from recon3d import spires as SP
from recon3d.runrec import RunRecord

RULES = ("none", "cell", "closed"); SETS = [(r, "first") for r in RULES] + [("none", "near"), ("cell", "near")]; K = CO.K; THREADS = int(os.environ.get("WORKERS", "2")); ROOT = Path(__file__).resolve().parents[2]
FALL = np.array([[0.87, 0.76, 0.68], [0.88, 0.78, 0.69], [0.88, 0.78, 0.67]])     # Section 7.5: V at 30, 45, 60 deg of the three cameras
_t = np.radians([30.0, 45.0, 60.0]); LENS = np.linalg.lstsq(np.c_[_t ** 2, _t ** 4], np.log(FALL).T, rcond=None)[0].T


def fall(cam, deg):
    t = np.radians(np.minimum(deg, 62.0)); return np.exp(LENS[cam, 0] * t ** 2 + LENS[cam, 1] * t ** 4)


def setup(smoke):
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); t0, t1 = (ts[0] + 100, ts[0] + 160) if smoke else (ts[0] + 1, ts[-1] - 1)
    z = zipfile.ZipFile(SP.seq_dir("kb04") / "raw/images.zip"); return ts, T, t0, t1, z, DC.jobs_of(z, ts, t0, t1)


def the_map(out, ts, T, t0, t1):
    f = out / "map.npy"
    if not f.exists():
        np.save(f, CO.build_map(SP.Sweeps("kb04"), ts, T, t0, t1))
    return np.load(f)


def views(out, smoke, budget, cells):
    t = time.time(); ts, T, t0, t1, z, jobs = setup(smoke); M = the_map(out, ts, T, t0, t1); N = len(M); B = DC.Blocks(M); cams = CO.cameras(); from PIL import Image
    A = {}; start = 0; part = out / "near.npz"
    if part.exists():
        with np.load(part) as f:
            start = int(f["done"]); A = {k: f[k] for k in f.files if k != "done"}
    else:
        for r in ("none", "cell"):                                      # colour, range in mm, angle from the axis in half degrees
            A[f"C_{r}_near"] = np.zeros((N, K, 3), np.uint8); A[f"k_{r}_near"] = np.full((N, K), 65535, np.uint16); A[f"a_{r}_near"] = np.zeros((N, K), np.uint8)
    pose = lambda c, ti: SP.T_CAM_LIDAR[c] @ np.linalg.inv(SP.T_BASE_LIDAR) @ np.linalg.inv(SP.interp(ts, T, [ti])[0])
    angle = lambda q: np.rint(2 * np.degrees(np.arctan2(np.hypot(q[:, 0], q[:, 1]), q[:, 2]))).astype(np.uint8)

    def view(job):
        c, name, ti = job; Tc = pose(c, ti); idx = np.sort(np.concatenate([B.order[s] for s in B.near(np.linalg.inv(Tc)[:3, 3], CO.DMAX)])); P = M[idx] @ Tc[:3, :3].T + Tc[:3, 3]
        with zipfile.ZipFile(SP.seq_dir("kb04") / "raw/images.zip") as own:
            im = np.asarray(Image.open(io.BytesIO(own.read(name))).convert("RGB"))
        i0, uv = CO.visible(cams[c], P, False); i1, _ = CO.visible(cams[c], P, True); q = P[i0]
        return idx[i0], im[np.round(uv[:, 1]).astype(int), np.round(uv[:, 0]).astype(int)], np.rint(np.linalg.norm(q, axis=1) * 1000).astype(np.uint16), angle(q), np.searchsorted(i0, i1)

    done = start
    with ThreadPoolExecutor(THREADS) as pool:
        for s in range(start, len(jobs), 2 * THREADS):
            for idx, col, mm, ang, seen in pool.map(view, jobs[s:s + 2 * THREADS]):
                for r, j in (("none", np.arange(len(idx))), ("cell", seen)):
                    key = A[f"k_{r}_near"]; have = key[idx[j]]; at = have.argmax(1); b = mm[j] < have[np.arange(len(j)), at]; i, n, g = idx[j[b]], at[b], j[b]
                    key[i, n] = mm[g]; A[f"C_{r}_near"][i, n] = col[g]; A[f"a_{r}_near"][i, n] = ang[g]
            done = min(len(jobs), s + 2 * THREADS)
            if time.time() - t > budget:
                break
    if done == len(jobs):                                               # the first six, and the angle of those of the cells
        with np.load(cells / ("smoke" if smoke else "full") / "views_part.npz") as f:
            assert int(f["N"]) == N and int(f["done"]) == len(jobs); A["leak"] = f["leak"]
            for r in RULES:
                A[f"C_{r}_first"] = f[f"C_{r}"]; A[f"k_{r}_first"] = np.where(f[f"T_{r}"] < 0, 65535, f[f"T_{r}"]).astype(np.uint16)
        k = A["k_cell_first"]; a = np.zeros((N, K), np.uint8); at = np.argsort(k.ravel(), kind="stable"); cut = np.searchsorted(k.ravel()[at], np.arange(len(jobs) + 1))
        for nr, (c, _, ti) in enumerate(jobs):
            w = at[cut[nr]:cut[nr + 1]]; Tc = pose(c, ti); a.ravel()[w] = angle(M[w // K] @ Tc[:3, :3].T + Tc[:3, 3])
        A["a_cell_first"] = a
    name = "views" if done == len(jobs) else "near"
    with open(out / "part.tmp", "wb") as fh:
        np.savez(fh, done=done, **A)
    os.replace(out / "part.tmp", out / f"{name}.npz"); print("images", done, "of", len(jobs), round(time.time() - t), "s", flush=True); raise SystemExit(0 if done == len(jobs) else 3)


def survey(out, smoke):
    """Nearest survey point within 10 cm of every map point: distance, place, colour."""
    t = time.time(); M = np.load(out / "map.npy"); p = SP.tls_path("kb04"); rec = np.dtype([("i", "<f4"), ("rgb", "<u4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("pad", "<u4")])
    with open(p, "rb") as fh:
        head = b""
        while not head.endswith(b"DATA binary\n"):
            head += fh.read(1)
    n = (os.path.getsize(p) - len(head)) // rec.itemsize; assert len(head) + n * rec.itemsize == os.path.getsize(p) and n == 64_603_395
    best = np.full(len(M), np.inf, np.float32); X = np.zeros((len(M), 3), np.float32); col = np.zeros((len(M), 3), np.uint8); lo, hi = M.min(0) - 0.2, M.max(0) + 0.2
    for a in range(0, n, 3_000_000):
        q = np.fromfile(p, rec, min(3_000_000, n - a), offset=len(head) + a * rec.itemsize); P = np.c_[q["x"], q["y"], q["z"]].astype(np.float64); k = np.all((P > lo) & (P < hi), 1); P, u = P[k], q["rgb"][k]
        if not len(P):
            continue
        sq = np.unique(np.floor(P / 2).astype(np.int64) @ [1, 10 ** 5, 10 ** 10]); near = np.zeros(len(M), bool)      # 2 m boxes that hold survey points of this part
        for s in np.stack(np.meshgrid([-0.11, 0.11], [-0.11, 0.11], [-0.11, 0.11]), -1).reshape(-1, 3):
            near |= np.isin(np.floor((M + s) / 2).astype(np.int64) @ [1, 10 ** 5, 10 ** 10], sq)
        i = np.nonzero(near)[0]; d, j = cKDTree(P, balanced_tree=False, compact_nodes=False).query(M[i], distance_upper_bound=0.10, workers=THREADS)
        b = np.isfinite(d) & (d < best[i]); i, j = i[b], j[b]; best[i] = d[b]; X[i] = P[j]; col[i] = np.c_[(u[j] >> 16) & 255, (u[j] >> 8) & 255, u[j] & 255]
        print(a, len(i), round(time.time() - t), "s", flush=True)
    np.savez(out / "survey.npz", d=best, xyz=X, rgb=col)


class Score:
    """Residuals judged half against half, and bootstrap over blocks from one histogram per block (bins of 1/50 level)."""

    def __init__(self, xy, truth, rng):
        self.blk = CO.blocks(xy); self.nb = self.blk.max() + 1; self.half = rng.permutation(self.nb)[self.blk] % 2 == 0; self.truth = truth
        self.draws = rng.multinomial(self.nb, np.full(self.nb, 1 / self.nb), 200).astype(np.float64)

    def residual(self, X):
        o = np.empty(len(self.truth), np.float32)
        for h in (self.half, ~self.half):
            e = 0.0
            for c in range(3):
                y = self.truth[~h, c].astype(np.float64); f = np.median(y) if X is None else np.polyval(np.polyfit(X[~h, c].astype(np.float64), y, 1), X[h, c]); e = e + np.abs(f - self.truth[h, c])
            o[h] = e / 3
        return o

    def boot(self, v, q=50, sel=None):
        b, v = (self.blk, v) if sel is None else (self.blk[sel], v[sel]); n = 12800; H = np.bincount(b * n + np.minimum(v * 50, n - 1).astype(np.int64), minlength=self.nb * n).reshape(self.nb, n).astype(np.float64)      # whole numbers, exact as floats, and many times faster to multiply
        c = np.cumsum(self.draws @ H, 1); return (c < c[:, -1:] * q / 100).sum(1) / 50

    def diff(self, a, b, q=50, sa=None, sb=None):
        f = lambda v, s: float(np.percentile(v if s is None else v[s], q)); return [f(a, sa) - f(b, sb), float((self.boot(a, q, sa) - self.boot(b, q, sb)).std())]


def median_colour(A, r, w, at, lens=None):
    out = np.full((len(at), 3), np.nan, np.float32)
    for s in range(0, len(at), 400_000):
        i = at[s:s + 400_000]; C = A[f"C_{r}_{w}"][i].astype(np.float32); C[A[f"k_{r}_{w}"][i] == 65535] = np.nan
        if lens is not None:
            C /= lens(r, w, i)[:, :, None]
        out[s:s + len(i)] = np.nanmedian(C, 1)
    return out


def score(out, smoke):
    t = time.time(); ts, T, t0, t1, z, jobs = setup(smoke); M = np.load(out / "map.npy"); A = np.load(out / "views.npz"); assert int(A["done"]) == len(jobs)
    A = {k: A[k] for k in A.files}; S = np.load(out / "survey.npz"); rng = np.random.default_rng(3701); ref = json.loads((ROOT / f"results/ch37/diag_cell/{'smoke' if smoke else 'full'}.json").read_text())
    n = {k[2:]: (A[k] != 65535).sum(1) for k in A if k[0] == "k"}; res = dict(smoke=smoke, map_points=len(M), images=len(jobs)); count = {r: int((n[f"{r}_first"] > 0).sum()) for r in RULES}
    at = np.nonzero((S["d"] <= 0.03) & np.all([v > 0 for v in n.values()], 0))[0]; truth = S["rgb"][at].astype(np.float32); Q = Score(M[at], truth, rng); cam_of = np.array([j[0] for j in jobs])
    row = lambda v: dict(median=float(np.median(v)), p90=float(np.percentile(v, 90))); corr = lambda v: [float(np.corrcoef(v[:, c], truth[:, c])[0, 1]) for c in range(3)]
    below = lambda v: bool(v[0] < -3 * v[1]); part = out / "score_part.json"; stored = json.loads(part.read_text()) if part.exists() else {}
    def keep_part():                                                      # results so far and the state of the random numbers, for the next call
        part.write_text(json.dumps(dict(res=res, state=rng.bit_generator.state)))
    if stored:
        res = stored["res"]; rng.bit_generator.state = stored["state"]
    if "Q1" not in res:
        med = {(r, w): median_colour(A, r, w, at) for r, w in SETS}; rs = {k: Q.residual(v) for k, v in med.items()}
        slope = lambda v: [float(np.polyfit(v[:, c].astype(float), truth[:, c], 1)[0]) for c in range(3)]
        res.update(points=len(at), blocks=int(Q.nb), coloured=count, scores={f"{r}_{w}": dict(row(rs[r, w]), corr=corr(med[r, w]), gain=slope(med[r, w])) for r, w in med})
        off = {r: abs(res["scores"][f"{r}_first"]["median"] - ref["C2"][r]["median"]) for r in RULES}
        res["S0"] = dict(count_differences=[abs(count[r] - ref["settings"][r]["coloured"]) for r in RULES], median_differences=off); res["S0"]["PASS"] = max(res["S0"]["count_differences"]) == 0 and max(off.values()) <= 0.15
        mix = med["cell", "first"][rng.permutation(len(at))]; one, shuffled = Q.residual(None), Q.residual(mix); own = float(Q.residual(truth).max()); res["scores"].update(one_colour=row(one), shuffled=dict(row(shuffled), corr=corr(mix)))
        res["S1"] = dict(shuffled_corr=corr(mix), own_colours_max=own, PASS=bool(max(map(abs, corr(mix))) < 0.01 and own < 1e-3)); print("S0", res["S0"], "S1", res["S1"], flush=True)
        a = np.nonzero((S["d"] <= 0.03) & (n["none_first"] > 0) & (n["cell_first"] > 0))[0]; tr = S["rgb"][a].astype(np.float64); X = {r: median_colour(A, r, "first", a) for r in ("cell", "none")}; g = [np.polyfit(X["cell"][:, c].astype(float), tr[:, c], 1) for c in range(3)]
        exact = {r: abs(float(np.median(np.mean([np.abs(np.polyval(g[c], X[r][:, c].astype(float)) - tr[:, c]) for c in range(3)], 0))) - ref["survey_as_published"][r]["median"]) for r in X}; del X, tr
        keep, other, r20 = Q.half, {r: [] for r in RULES}, np.random.default_rng(3704)
        for _ in range(20):
            Q.half = r20.permutation(Q.nb)[Q.blk] % 2 == 0
            for r in RULES:
                other[r].append(float(np.median(Q.residual(med[r, "first"]))))
        Q.half = keep; res["H_halves"] = dict(published_score_off=exact, record={r: ref["C2"][r]["median"] for r in RULES}, other_halves={r: [min(v), max(v)] for r, v in other.items()})
        res["H_halves"]["supported"] = bool(max(exact.values()) <= 0.01 and all(min(other[r]) <= ref["C2"][r]["median"] <= max(other[r]) for r in RULES)); print("H_halves", res["H_halves"], flush=True)
        d = {}
        for r in RULES:
            d[f"{r}_minus_one_colour"] = Q.diff(rs[r, "first"], one); d[f"{r}_minus_shuffled"] = Q.diff(rs[r, "first"], shuffled)
        for r in ("none", "cell"):
            d[f"{r}_near_minus_first"] = Q.diff(rs[r, "near"], rs[r, "first"]); d[f"{r}_near_minus_one_colour"] = Q.diff(rs[r, "near"], one)
        for w in ("first", "near"):
            for a, b in (("cell", "none"), ("closed", "none"), ("closed", "cell"))[:3 if w == "first" else 1]:
                for q in (50, 90):
                    d[f"{a}_minus_{b}_{w}_p{q}"] = Q.diff(rs[a, w], rs[b, w], q)
        f, g = d["cell_minus_none_first_p50"], d["cell_minus_none_near_p50"]; res["differences"] = d
        res["Q1"] = {k: below(v) for k, v in d.items() if "one_colour" in k or "shuffled" in k}; res["Q2_independent_of_choice"] = bool(below(g) and g[0] <= f[0] / 2)
        dose = {}
        for share in (0.02, 0.05, 0.1):                                       # how many wholly wrong colours the score would notice
            X = med["cell", "first"].copy(); k = rng.random(len(X)) < share; X[k] = mix[k]; dose[share] = Q.diff(Q.residual(X), rs["cell", "first"])
        res["share_of_random_colours"] = dose; print(json.dumps({k: res[k] for k in ("scores", "differences", "Q1", "Q2_independent_of_choice", "share_of_random_colours")}, indent=1), flush=True)
        keep_part(); return None
    first = {("cell", w): median_colour(A, "cell", w, at) for w in (("first", "near") if "Q4" not in res else ())}; med = first; rs = {k: Q.residual(v) for k, v in med.items()}

    if "Q4" not in res:
        # Q3: the camera of a view is known from the image's number, stored for the first six only
        def lens(r, w, i):
            a = A[f"a_{r}_{w}"][i] / 2.0; k = A[f"k_{r}_{w}"][i]; o = np.ones(a.shape, np.float32); ok = k != 65535; c = np.zeros(a.shape, int); c[ok] = cam_of[k[ok]] if w == "first" else 0
            for q in range(3) if w == "first" else (None,):
                m = ok & ((c == q) if q is not None else True); o[m] = fall(q, a[m]) if q is not None else np.mean([fall(j, a[m]) for j in range(3)], 0)
            return o
        res["Q3"] = {}
        for w in ("first", "near"):
            v = median_colour(A, "cell", w, at, lens); e = Q.residual(v); b = Q.diff(e, rs["cell", w]); res["Q3"][w] = dict(row(e), corr=corr(v), minus_uncorrected=b, helps=below(b))
        print("Q3", res["Q3"], flush=True)

        # Q4: spread of a point's views, in fifths
        has = n["cell_first"][at] >= 4; i4 = np.nonzero(has)[0]; sp = np.full(len(at), np.nan, np.float32); lk = np.zeros(len(at), np.float32)
        for s in range(0, len(i4), 400_000):
            i = i4[s:s + 400_000]; C = A["C_cell_first"][at[i]].astype(np.float32); no = A["k_cell_first"][at[i]] == 65535; C[no] = np.nan
            sp[i] = np.nanmedian(np.abs(C - med["cell", "first"][i][:, None]).mean(2), 1); lk[i] = (A["leak"][at[i]] & ~no).sum(1) / (~no).sum(1)
        cut = np.percentile(sp[has], [20, 40, 60, 80]); fifth = np.where(has, np.searchsorted(cut, np.nan_to_num(sp)), -1); e = rs["cell", "first"]; top, rest = fifth == 4, (fifth >= 0) & (fifth < 4)
        res["Q4"] = dict(points=int(has.sum()), limits=[float(c) for c in cut], fifths=[dict(row(e[fifth == j]), half_of_views_hidden=float((lk[fifth == j] >= 0.5).mean())) for j in range(5)],
                         top_minus_rest=Q.diff(e, e, 50, top, rest)); v = res["Q4"]["top_minus_rest"]; res["Q4"]["useful"] = bool(v[0] > 3 * v[1]); print("Q4", res["Q4"], flush=True)
        keep_part(); return None

    # Q5: the two views compared by diag_cell (first stored, and the one furthest from it in time), pairs of different images only
    del med, rs, first, Q, truth, S; A = {k: v for k, v in A.items() if k[:7] in ("C_none_", "C_cell_", "k_none_", "k_cell_") and k.endswith("first")}
    when = np.array([j[2] for j in jobs]); P = {}
    for r in ("none", "cell"):
        keep = []
        for s in range(0, len(M), 1_000_000):
            o, C = A[f"k_{r}_first"][s:s + 1_000_000], A[f"C_{r}_first"][s:s + 1_000_000]; r_ = np.arange(len(o)); tm = np.where(o == 65535, np.nan, when[np.minimum(o, len(when) - 1)])
            gap = np.abs(tm - tm[:, :1]); far = np.where(np.isfinite(gap), gap, -1).argmax(1); g_ = gap[r_, far]
            keep.append((g_, o[:, 0], o[r_, far], (n[f"{r}_first"][s:s + 1_000_000] >= 2) & (np.nan_to_num(g_) >= 2), np.abs(C[:, 0].astype(np.float32) - C[r_, far]).mean(1)))
        P[r] = dict(zip(("gap", "a", "b", "ok", "d"), map(np.concatenate, zip(*keep))))
    x, y = P["cell"], P["none"]; eq = x["ok"] & y["ok"] & (np.abs(np.nan_to_num(x["gap"]) - np.nan_to_num(y["gap"])) <= 0.5); same = eq & (x["a"] == y["a"]) & (x["b"] == y["b"]); k = np.nonzero(eq & ~same)[0]
    R = Score(M, np.zeros((len(M), 1)), rng); b = R.diff(x["d"], y["d"], 50, k, k)
    res["Q5"] = dict(equal_gap=int(eq.sum()), same_images=int(same.sum()), different_images=len(k), cell=float(np.median(x["d"][k])), none=float(np.median(y["d"][k])), cell_minus_none=b, gap_explains=bool(abs(b[0]) <= 3 * b[1]))
    print("Q5", res["Q5"], flush=True); res["seconds"] = time.time() - t; return res


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("stage", choices=("views", "survey", "score")); a.add_argument("--smoke", action="store_true"); a.add_argument("--cells", type=Path); a.add_argument("--budget", type=float, default=1e9)
    a = a.parse_args(); out = Path(a.out) / ("smoke" if a.smoke else "full"); out.mkdir(parents=True, exist_ok=True)
    if a.stage == "views":
        views(out, a.smoke, a.budget, a.cells)
    elif a.stage == "survey":
        survey(out, a.smoke)
    else:
        seq = SP.seq_dir("kb04")
        with RunRecord(out, dict(smoke=a.smoke, views=K, lens=LENS.tolist()), [seq / "raw/images.zip", seq / "raw/lidar-clouds.zip", seq / "processed/trajectory/gt-tum.txt", SP.tls_path("kb04")]):
            res = score(out, a.smoke)
            if res:
                (out / "diag_colour.json").write_text(json.dumps(res, indent=1))
        if res is None:
            raise SystemExit(3)
