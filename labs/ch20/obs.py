"""Chapter 20 lab: error against the number of observations.

    python -W error -m labs.ch20.obs RUNS_DIR [--smoke]

Fusion is Chapter 18's, projective distance, 5 cm voxels, truncation 15 cm, unit weights, its edge meshing rule. It
keeps the update count W of every voxel, and the mean is independent of the order of the updates.

Region, by a rule that reads no survey: the 2 x 2 block of Chapter 16's 25 m squares with the most returns
(duplicates removed). Each square is fused with the returns of its neighbours within 0.4 m, as in Chapter 18.
Observation levels: the sweeps whose index i has i % k == j, for k = 32, 16, 8, 4, 2, 1 (j = 0), and j = 0, 1, 2 at
k = 8 for the subset measure.

20.1, five conditions, each built from the same returns. Conditions 1-4 are simulations: they use the survey to make
synthetic returns with a known error. That is not reconstruction input, since no method under test sees the survey.
 1 static: each return is moved along its own ray onto the plane fitted to its 16 nearest survey points within 10 cm
   (dropped if fewer than 6, if the ray meets the plane at less than 6 degrees, or if it would move more than 10 cm;
   counted), then given N(0, 2 cm) of range noise, the precision the manual states
 2 walkers: condition 1, plus ten synthetic walkers, upright cylinders of radius 0.3 m from 2.0 m to 0.2 m below the
   sensor, each walking a straight line at 1.2 m/s for 60 s past a random point near the path. A ray that meets a
   walker ends there
 3 bias: condition 1 with every range 2 cm too long
 4 pose: condition 1 with every sweep moved rigidly about its first origin by N(0, 2 cm) per axis and N(0, 0.2 deg)
   about each axis
 5 real: the returns as recorded
20.2 measures, per condition: the slope of log(median |error|) against log(number of sweeps), the area under the
curve of median |error| over log2 of the number of sweeps, and the spread of median |error| over the three disjoint
subsets j = 0, 1, 2 at k = 8. The error of a mesh vertex is its distance to the plane fitted to its 16 nearest survey
points within 10 cm (at least 6; else to its nearest survey point). Each curve is measured twice: over every vertex
of each mesh, and over the fixed footprint of the 5 cm voxels that hold a vertex at the sparsest level (k = 32, j = 0)
of the same condition or method, so that the curve compares the same places. The footprint curve is the main one.
20.3 methods on the real returns, at every level: baseline (duplicates removed), every return, keyframes only (a sweep
is kept when the sensor has moved 0.5 m since the last kept one), Huber (a second pass weights each update by
min(1, 2 cm / |d - D1|), D1 the first pass's mean), count filter (returns removed before fusion if their 10 cm voxel
holds returns of fewer than 3 sweeps, a dynamic-object removal that needs no survey). Free-space carving inside the
fusion is not run: Chapter 17 found it costly and it would need every ray of the walk through the region.
20.4 attribution: 1 million random real returns of the region with no survey point within 5 cm, each given one cause
by rules applied in order: second surface (the later echo of a pair whose echoes differ), range bias (a survey
point within 5 to 15 cm of the return lies within 2 cm of its ray), mixed pixel (the ray passed within 3 cm of a
survey point in the last metre before the return and a survey point lies within 3 cm of the ray in the 3 m beyond
it), foreground (only the latter), unsurveyed (neither).
Precision and recall at 5 cm as in Chapter 16 (samples one per 4 cm2; recall of survey points within 15 m of the
path), counted per square against the square's own samples, and resampled over 10 m blocks (2,000 times).

Answerability, before this module was written. Chapter 19's paired standard errors between two fusions of the same
returns were 0.002 to 0.005 in precision over the walk; the region holds 36 % of the returns, so they grow by about
1.7 and differences of about 0.02 are detectable. Under condition 1 halving the observations should raise the median
error by a factor of up to 1.41, so the slope it predicts, -0.5 where noise dominates, differs from the slope of 0 of
a curve that does not improve by far more than any plausible block noise; the smoke run measures the slope's se, and
if it exceeds 0.1 the comparison of slopes stops there.

Checks, written before the first run:
 S1 (known answer) Chapter 18's plane (1 cm noise, about 100 returns per 5 cm column), fused from the rays of every
    k-th position for k = 32, 16, 8, 4: the slope of log median |z - z0| against log returns is within -0.5 +- 0.1
 S2 (known answer, order) one square of the real returns fused in reverse order gives the same mean in every voxel
    to 1e-9 m and the same triangles
 A1 (accounting) the region's own returns equal the sum of Chapter 18's returns over its four squares (73,859,403 on
    the full run), and each level's returns equal the sum of its sweeps' returns
 A2 (accounting) in condition 2 every replaced return became shorter, and some were replaced
 S3 (simulation accounting, added before the second smoke run, see History) condition 1 without noise: the
    returns of the largest square lie at a median distance of at most 5 mm from the survey
 R1 (reproduction) the baseline at k = 1 gives, square by square, Chapter 18's triangle counts for the projective
    distance
History: S1 failed on the first smoke run, slope -0.606. diag_s1.py: the per-voxel law error ~ sigma / sqrt(W) holds
from k = 16 down; at k = 32 (median 5 updates per voxel) noise adds crossings and 22 % more error. S1 stays failed.
The first full run stopped on an invalid multiply in the walkers: rays without a hit carried s = inf, and rows the
snapping had dropped carried NaN. Those rows are now skipped and a miss is s = 2, outside the segment; no result of
the smoke run changed. The second full run was stopped by the memory limit with two of the largest fusions at once;
each fusion is now kept on disk when it finishes, and the largest run one at a time.
The same smoke run showed a flat curve under condition 1 (median 15.88 mm at k = 8 to 1). diag_static.py: without
noise the error was the same, and the returns, moved then to the foot of their nearest survey point, lay a median
17.3 mm from the survey. Moving along the ray to that depth leaves the return off the surface on oblique rays. The
simulation now intersects the ray with a local plane of the survey, and S3 checks it. R1 failed on the same run by up
to 8 of 486,825 triangles: Chapter 16 stores the bucketed returns as float32 and Chapter 18 fused those. The returns
are now rounded the same way.
S3 failed on the third smoke run, 7.6 mm. diag_floor.py: survey points held out of the survey lie a median 10.2 mm
from their nearest remaining neighbour and 2.2 mm from the plane of their 16 nearest; the snapped returns lie 7.6 mm
and 0.57 mm. Distance to the nearest survey point has a floor near 1 cm, which S3's limit and the curves' first
measure did not allow for. S3 stays failed. The error of a vertex was changed, before the full run, from the
distance to the nearest survey point to the distance to the local survey plane. On the next smoke run the median under
condition 1 fell from 9.1 mm (k = 32) to 5.9 mm (k = 4) and rose to 6.6 mm (k = 1), as more distant and oblique
surfaces entered the mesh; the fixed-footprint curve was added then, before the full run.
A1 failed on the full run, 73,859,405 returns against 73,859,403; it had passed on the smoke run. diag_a1.py: this
chapter places a return in its square from the float32 value, Chapter 16 from float64, and 2 returns within 0.64
micrometres of an outer edge of the region enter it this way, none leave. A1 stays failed. The fusions are unchanged,
since those returns are halo in Chapter 18 and enter the same fusion; R1 passes exactly.
Found 22 Dec 2026: 20.4's rays are sampled every 2 cm (range bias) and 5 cm (mixed pixel, foreground), too coarse for its
tolerances of 2 and 3 cm: a survey point near the edge of the tolerance falls between two samples. On 20,000 off-survey
returns of the region's first square, every 12th chunk of the full run, samples every 0.5 and 1 cm (attribute(..., fine=True))
move range bias from 27.1 to 29.8 %, unsurveyed from 20.9 to 19.3 %, foreground from 28.4 to 27.2 % and mixed pixel from 3.2 to
3.4 %; second surface does not depend on it. The published table keeps the coarse samples.
Prediction, not a check: under condition 1 the slope is between -0.5 and -0.3 (the survey's own noise sets a floor);
under conditions 3 and 4 the curve flattens; under condition 5 its slope is closer to 0 than under condition 1.
SMOKE (--smoke): the 60 sweeps of Chapter 16's smoke run, 200 resamples. Writes obs.json.
"""
import json, os, pickle, sys, time, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord
import labs.ch15.accumulate as A
import labs.ch16.surfaces as M
import labs.ch18.fusion as F
import labs.ch19.export as E
from labs.ch13.floor import blocks

LEVELS, OFFK, NOFF = (32, 16, 8, 4, 2, 1), 8, 3
CONDS = ("static", "walkers", "bias", "pose", "real")
METHODS = ("every", "keyframes", "huber", "countfilter")
SIGMA, BIAS, POSE_T, POSE_R, SNAP = 0.02, 0.02, 0.02, 0.2, 0.10
NW, WR, WV, WT = 10, 0.3, 1.2, 60.0
HUBER, KEYFRAME, MINSW = 0.02, 0.5, 3
BINS = np.r_[np.arange(0, 500.25, 0.25), np.inf]                        # |error| in mm
WORKERS = int(os.environ.get("OBS_WORKERS", "3"))
G = {}                                                                  # shared with forked workers


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- data
def counts(chunks):
    """Returns per 25 m square, duplicates removed, over the whole export (one chunk at a time)."""
    cnt = {}
    for f in sorted(Path(chunks).glob("*.npz")):
        z = np.load(f); tk = np.floor(z["P"][(z["F"] & 1) == 0, :2].astype(np.float32).astype(np.float64) / M.TILE).astype(np.int64)
        u, c = np.unique(tk, axis=0, return_counts=True)
        for key, n in zip(map(tuple, u), c):
            cnt[key] = cnt.get(key, 0) + int(n)
    return cnt


def region(cnt):
    """The 2 x 2 block of 25 m squares with the most returns, duplicates removed."""
    best = max(((sum(cnt.get((i + a, j + b), 0) for a in (0, 1) for b in (0, 1)), (i, j)) for i, j in cnt))
    i, j = best[1]; return [(i + a, j + b) for a in (0, 1) for b in (0, 1)]


def load(chunks, lo, hi):
    """The returns of the export inside [lo, hi) in x and y, rounded to float32 as Chapter 16 stores its buckets
    (Chapters 16-18 fused those): P float32, origin index into the region's own origins, sweep, flags."""
    Ps, gs, ss, fs, Os, off = [], [], [], [], [], 0
    for f in sorted(Path(chunks).glob("*.npz")):
        z = np.load(f); P = z["P"].astype(np.float32); m = np.all((P[:, :2] >= lo) & (P[:, :2] < hi), 1)
        gz = z["G"][m]; ug, inv = np.unique(gz, return_inverse=True)
        Ps.append(P[m]); gs.append(inv.ravel().astype(np.int64) + off); ss.append(z["S"][gz]); fs.append(z["F"][m])
        Os.append(z["O"][ug].astype(np.float32)); off += len(ug)
    return (np.concatenate(Ps), np.concatenate(gs).astype(np.int32), np.concatenate(ss).astype(np.int32),
            np.concatenate(fs), np.concatenate(Os).astype(np.float64))


# ---------------------------------------------------------------- conditions
def snapped(P, O, chunk=500_000):
    """Each return moved along its own ray onto the plane fitted to the 16 survey points nearest to it (all within
    SNAP); NaN where fewer than 6 lie within SNAP, the ray meets the plane at less than 6 degrees, or the
    intersection is more than SNAP from the return."""
    Q = np.full_like(P, np.nan); Gs = G["survey"]
    for c0 in range(0, len(P), chunk):
        p, o = P[c0:c0 + chunk], O[c0:c0 + chunk]; d, i = G["tree"].query(p, k=16, distance_upper_bound=SNAP, workers=4)
        ok = np.isfinite(d).sum(1) >= 6; i = np.where(np.isfinite(d), i, i[:, :1]); w = np.isfinite(d)[..., None]
        X = Gs[np.minimum(i, len(Gs) - 1)]; c = (X * w).sum(1) / np.maximum(w.sum(1), 1); Y = (X - c[:, None]) * w
        n = np.linalg.eigh(np.einsum("nki,nkj->nij", Y, Y))[1][:, :, 0]; u = (p - o) / np.linalg.norm(p - o, axis=1)[:, None]
        nu = np.einsum("ij,ij->i", n, u); ok &= np.abs(nu) > np.sin(np.radians(6))
        t = np.einsum("ij,ij->i", n, c - o) / np.where(ok, nu, 1.0); q = o + t[:, None] * u
        ok &= np.linalg.norm(q - p, axis=1) <= SNAP; Q[c0:c0 + chunk][ok] = q[ok]
    return Q


def plane_dist(Q, chunk=500_000):
    """Distance of each point to the plane fitted to its 16 nearest survey points within SNAP (at least 6), else to
    its nearest survey point."""
    out = np.empty(len(Q)); Gs = G["survey"]
    for c0 in range(0, len(Q), chunk):
        q = Q[c0:c0 + chunk]; d, i = G["tree"].query(q, k=16, distance_upper_bound=SNAP, workers=4)
        ok = np.isfinite(d).sum(1) >= 6; w = np.isfinite(d)[..., None]
        X = Gs[np.minimum(np.where(np.isfinite(d), i, i[:, :1]), len(Gs) - 1)]; c = (X * w).sum(1) / np.maximum(w.sum(1), 1)
        Y = (X - c[:, None]) * w; n = np.linalg.eigh(np.einsum("nki,nkj->nij", Y, Y))[1][:, :, 0]
        e = np.abs(np.einsum("ij,ij->i", q - c, n)); nn = G["tree"].query(q[~ok], workers=4)[0] if (~ok).any() else np.zeros(0)
        e[~ok] = nn; out[c0:c0 + chunk] = e
    return out


def walkers_hit(P, O, t, zsen):
    """Shorten each ray that meets a walker at its sweep's time. Returns new P and the replaced mask."""
    P = P.copy(); hit = np.zeros(len(P), bool); d = P - O; L0 = np.linalg.norm(d, axis=1)
    for w in G["walkers"]:
        m = (np.abs(t - w["t0"]) <= WT / 2) & np.isfinite(P[:, 0])          # rows dropped by the snapping stay dropped
        if not m.any():
            continue
        c = w["c"] + np.outer(t[m] - w["t0"], w["v"]); o, dd = O[m, :2] - c, d[m, :2]
        a = (dd ** 2).sum(1); b = 2 * (o * dd).sum(1); cc = (o ** 2).sum(1) - WR ** 2; disc = b * b - 4 * a * cc
        s = np.where(disc >= 0, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * np.maximum(a, 1e-12)), 2.0)   # 2: no hit
        z = O[m, 2] + s * d[m, 2]; zs = zsen[m]
        ok = (disc >= 0) & (s > 0) & (s < 1) & (z <= zs - 0.2) & (z >= zs - 2.0)
        idx = np.nonzero(m)[0][ok]; P[idx] = O[idx] + s[ok, None] * d[idx]; hit[idx] = True; d[idx] = P[idx] - O[idx]
    G["_longer"] = int((np.linalg.norm(d[hit], axis=1) >= L0[hit]).sum())
    return P, hit


def condition(cond, idx):
    """Returns (P, O) of condition cond for the region rows idx, NaN rows dropped by the caller."""
    P, O = G["P"][idx].astype(np.float64), G["O"][G["g"][idx]]
    if cond == "real":
        return P, O, None
    Q = snapped(P, O); u = (Q - O) / np.linalg.norm(Q - O, axis=1)[:, None]
    Q = Q + u * (G["noise"][idx, None].astype(np.float64) + (BIAS if cond == "bias" else 0.0))
    if cond == "pose":
        sw = G["s"][idx]; Rm, T, C = G["pose"]["R"][sw], G["pose"]["t"][sw], G["pose"]["c"][sw]
        Q = np.einsum("nij,nj->ni", Rm, Q - C) + C + T; O = np.einsum("nij,nj->ni", Rm, O - C) + C + T
    hit = None
    if cond == "walkers":
        Q, hit = walkers_hit(Q, O, G["t"][idx].astype(np.float64), G["zsensor"][idx].astype(np.float64))
    return Q, O, hit


# ---------------------------------------------------------------- fusion of one square
def huber_fuse(O, P, lo_k, hi_k):
    key, D1, W1, _ = F.fuse(O, P, "proj", lo_k, hi_k)
    ks, ss, ws = [], [], []
    for c0 in range(0, len(P), 500_000):
        k, d, r = F.updates(O[c0:c0 + 500_000], P[c0:c0 + 500_000], "proj")
        m = np.all((k[:, :2] >= lo_k) & (k[:, :2] < hi_k), 1); pk = A.pack(k[m]); d = d[m]
        i = np.searchsorted(key, pk); w = np.minimum(1.0, HUBER / np.maximum(np.abs(d - D1[i]), 1e-12))
        u, inv = np.unique(pk, return_inverse=True); ks.append(u); ss.append(np.bincount(inv, w * d, len(u))); ws.append(np.bincount(inv, w, len(u)))
    k = np.concatenate(ks); u, inv = np.unique(k, return_inverse=True)
    s = np.bincount(inv, np.concatenate(ss), len(u)); w = np.bincount(inv, np.concatenate(ws), len(u))
    return u, s / w, w


def rows_for(name, k, j):
    m = G["dedup"].copy() if name != "every" else np.ones(len(G["P"]), bool)
    m &= (G["s"] % k) == j
    if name == "keyframes":
        m &= G["keyf"]
    if name == "countfilter":
        m &= G["cntok"]
    return m


def in_square(q, pad=0.0):
    lo = (np.array(q) * M.TILE).astype(np.float32); pad = np.float32(pad); return np.all((G["P"][:, :2] >= lo - pad) & (G["P"][:, :2] < lo + M.TILE + pad), 1)


def job(args):
    """One fusion of one square: (tag (name, kind, k, j[, "order"]), square, reverse)."""
    tag, sq, rev = args; cond = tag[0] if tag[0] in CONDS else "real"; t0 = time.time()
    m = rows_for(tag[0], tag[2], tag[3]); ins = in_square(sq)
    own = np.nonzero(m & ins)[0]; halo = np.nonzero(m & ~ins & in_square(sq, F.HALO))[0]
    rows = np.r_[own, halo]; P, O, hit = condition(cond, rows); ok = np.isfinite(P[:, 0]); n_own = int(ok[:len(own)].sum())
    keep_own = ok.copy(); keep_own[len(own):] = False
    P, O = P[ok], O[ok]; own_mask = keep_own[ok]
    if rev:
        P, O = P[::-1], O[::-1]
    lo = np.array(sq) * M.TILE; lo_k = np.round(lo / F.V).astype(np.int64); hi_k = lo_k + int(round(M.TILE / F.V))
    if tag[1] == "huber":
        key, D, W = huber_fuse(O, P, lo_k - 1, hi_k + 1)
    else:
        key, D, W, _ = F.fuse(O, P, "proj", lo_k - 1, hi_k + 1)
    Vt, Ft = F.mesh(key, D, W, lo_k, hi_k)
    res = dict(tag=list(map(str, tag)), square=list(sq), own=n_own, triangles=int(len(Ft)), seconds=0.0)
    if hit is not None:
        res["walker_hits"] = int(hit[:len(own)].sum()); res["walker_longer"] = G["_longer"]
    if rev or tag[-1] == "order":
        res["key"], res["D"] = key, D
    vs = Vt[np.unique(Ft)] if len(Ft) else np.zeros((0, 3))
    if G.get("diag"):                                                    # diag_static: update count of each vertex
        kv = A.pack(np.floor(vs / F.V).astype(np.int64)); i = np.searchsorted(key, kv); i[i == len(key)] = 0
        res["vW"] = np.where(key[i] == kv, W[i], np.nan); res["ve"] = 1e3 * G["tree"].query(vs, workers=4)[0]
    e = 1e3 * plane_dist(vs); bk = blocks(vs, 10, G["org"]) if len(vs) else np.zeros(0, np.int64)
    res["hist"] = {int(b): np.histogram(e[bk == b], BINS)[0] for b in np.unique(bk)}
    kv = A.pack(np.floor(vs / F.V).astype(np.int64)) if len(vs) else np.zeros(0, np.int64)
    if tag[2] == LEVELS[0] and tag[3] == 0:
        res["foot"] = np.unique(kv)
    ft = G.get("foot", {}).get((tag[0], tuple(sq)), np.unique(kv)); inf = np.isin(kv, ft)
    res["hist_f"] = {int(b): np.histogram(e[(bk == b) & inf], BINS)[0] for b in np.unique(bk[inf])}
    X = M.sample(Vt, Ft, np.random.default_rng(zlib.crc32(repr((tag, sq)).encode())))
    hp = G["tree"].query(X, distance_upper_bound=M.TAU, workers=1)[0] < M.TAU if len(X) else np.zeros(0, bool)
    bx = blocks(X, 10, G["org"]) if len(X) else np.zeros(0, np.int64)
    gn = G["near"][tuple(sq)]; hr = (cKDTree(X).query(G["survey"][gn], distance_upper_bound=M.TAU)[0] < M.TAU) if len(X) else np.zeros(len(gn), bool)
    bg = G["near_blk"][tuple(sq)]
    res["prec"] = {int(b): (int(hp[bx == b].sum()), int((bx == b).sum())) for b in np.unique(bx)}
    res["rec"] = {int(b): (int(hr[bg == b].sum()), int((bg == b).sum())) for b in np.unique(bg)}
    res["seconds"] = round(time.time() - t0, 1); return res


# ---------------------------------------------------------------- measures
def median_from(h):
    c = np.cumsum(h); i = np.searchsorted(c, c[-1] / 2); return float(BINS[i] + 0.125) if c[-1] else float("nan")


def summarise(runs, nb, rng, hk="hist"):
    """runs: {tag: [job results over squares]}. Per tag: median |error|, precision, recall, and block bootstrap draws."""
    blks = sorted({b for rs in runs.values() for r in rs for b in list(r["hist"]) + list(r["hist_f"]) + list(r["rec"]) + list(r["prec"])})
    bi = {b: i for i, b in enumerate(blks)}; draws = rng.integers(0, len(blks), (nb, len(blks)))
    W = np.stack([np.bincount(d, minlength=len(blks)) for d in draws])            # times each block is drawn
    out = {}
    for tag, rs in runs.items():
        H = np.zeros((len(blks), len(BINS) - 1)); Pp = np.zeros((len(blks), 2)); Rr = np.zeros((len(blks), 2))
        for r in rs:
            for b, h in r[hk].items():
                H[bi[b]] += h
            for b, v in r["prec"].items():
                Pp[bi[b]] += v
            for b, v in r["rec"].items():
                Rr[bi[b]] += v
        bh = W @ H; bp = W @ Pp; br = W @ Rr
        out[tag] = dict(median_mm=median_from(H.sum(0)), precision=float(Pp[:, 0].sum() / max(Pp[:, 1].sum(), 1)),
                        recall=float(Rr[:, 0].sum() / max(Rr[:, 1].sum(), 1)), triangles=int(sum(r["triangles"] for r in rs)),
                        returns=int(sum(r["own"] for r in rs)),
                        _bm=np.array([median_from(h) for h in bh]), _bp=bp[:, 0] / np.maximum(bp[:, 1], 1), _br=br[:, 0] / np.maximum(br[:, 1], 1))
    return out


def curve(s, name, sweeps):
    """Slope, area and subset spread of one condition or method, with bootstrap se."""
    use = [k for k in LEVELS if sweeps[k] > 0 and np.isfinite(s[(name, k, 0)]["median_mm"])]          # levels with data
    if len(use) < 2:                                                     # a smoke run can leave a method without levels
        return dict(levels_used=use, slope=float("nan"), slope_se=float("nan"), area_mm=float("nan"),
                    medians_mm=[s[(name, k, 0)]["median_mm"] for k in LEVELS])
    x = np.log([sweeps[k] for k in use]); y = np.log([s[(name, k, 0)]["median_mm"] for k in use])
    yb = np.log(np.stack([s[(name, k, 0)]["_bm"] for k in use], 1)); X = np.c_[np.ones_like(x), x]
    beta = np.linalg.lstsq(X, y, rcond=None)[0][1]; ok = np.all(np.isfinite(yb), 1)
    bb = np.linalg.lstsq(X, yb[ok].T, rcond=None)[0][1]
    lx = np.log2([sweeps[k] for k in use]); m = np.array([s[(name, k, 0)]["median_mm"] for k in use])
    area = float(np.trapezoid(m, lx) / (lx.max() - lx.min()))
    sub = [s[(name, OFFK, j)]["median_mm"] for j in range(NOFF)]
    return dict(levels_used=use, slope=float(beta), slope_se=float(bb.std()), area_mm=area, subset_mm=sub, subset_spread_mm=float(np.ptp(sub)),
                medians_mm=[s[(name, k, 0)]["median_mm"] for k in LEVELS], precision=[s[(name, k, 0)]["precision"] for k in LEVELS], recall=[s[(name, k, 0)]["recall"] for k in LEVELS],
                returns=[s[(name, k, 0)]["returns"] for k in LEVELS])


# ---------------------------------------------------------------- checks
def s1():
    rng = np.random.default_rng(20); o, p = F.plane(rng, sigma=0.01); lo, hi = np.array([-200, -200]), np.array([200, 200])
    n, med = [], []
    for k in (32, 16, 8, 4):
        sel = np.arange(len(p)) % k == 0; key, D, W, _ = F.fuse(o[sel], p[sel], "proj", lo, hi)
        Vt, Ft = F.mesh(key, D, W, lo + 1, hi - 1); vs = Vt[np.unique(Ft)]; vs = vs[np.all(np.abs(vs[:, :2]) < 1.5, 1)]
        n.append(sel.sum()); med.append(float(np.median(np.abs(vs[:, 2] - 0.013))))
    sl = float(np.polyfit(np.log(n), np.log(med), 1)[0])
    return dict(returns=[int(x) for x in n], median_abs_mm=[1e3 * m for m in med], slope=sl, PASS=bool(abs(sl + 0.5) <= 0.1))


def attribute(rows, rng, n, fine=False):
    """20.4 on a random sample of off-survey real returns of the region. fine: rays sampled every 0.5 and 1 cm, not 2 and 5."""
    short, long = (0.005, 0.01) if fine else (0.02, 0.05)
    P, O = G["P"][rows].astype(np.float64), G["O"][G["g"][rows]]; d = G["tree"].query(P, distance_upper_bound=M.TAU, workers=-1)[0]
    off = np.nonzero(~(d < M.TAU))[0]; pick = rng.choice(off, min(n, len(off)), replace=False); P, O = P[pick], O[pick]
    f = G["f"][rows][pick]; u = (P - O) / np.linalg.norm(P - O, axis=1)[:, None]; T = G["tree"]
    second = (f & 2) > 0
    def near_ray(s0, s1, tol):
        hit = np.zeros(len(P), bool)
        for s in np.arange(s0, s1, short if s1 - s0 < 0.5 else long):
            hit |= T.query(P + u * s, distance_upper_bound=tol, workers=-1)[0] < tol
        return hit
    bias = near_ray(-0.15, -0.05, 0.02) | near_ray(0.05, 0.15, 0.02)
    front = near_ray(-1.0, -0.05, 0.03); behind = near_ray(0.05, 3.0, 0.03)
    cause = np.full(len(P), "unsurveyed", object); cause[behind] = "foreground"; cause[front & behind] = "mixed pixel"
    cause[bias] = "range bias"; cause[second] = "second surface"
    u_, c_ = np.unique(cause, return_counts=True)
    return dict(off_survey=int(len(off)), region_returns=int(len(rows)), sampled=int(len(P)), causes={str(a): int(b) for a, b in zip(u_, c_)})


# ---------------------------------------------------------------- main
def prepare(root, out, smoke, rng, ref18):
    """Export (once), the region's returns, the survey near it, and every random draw of the conditions, into G."""
    if not (out / "chunks").exists():
        E.main(root, smoke)
    cnt = counts(out / "chunks"); sqs = region(cnt); lo = np.array(sqs).min(0) * M.TILE - F.HALO; hi = (np.array(sqs).max(0) + 1) * M.TILE + F.HALO
    P, g, s, f, O = load(out / "chunks", lo, hi); log("loaded", len(P))
    own_ret = sum(cnt.get(q, 0) for q in sqs); ref_ret = sum(t["returns"] for t in ref18["tiles"] if tuple(t["tile"]) in set(sqs))
    region_ = dict(squares=[list(q) for q in sqs], returns_dedup=own_ret, returns_every=int(np.all((P[:, :2] >= lo + F.HALO) & (P[:, :2] < hi - F.HALO), 1).sum()))
    # survey of the region, evaluation and simulation only
    Gs = xyz(read_pcd(S.tls_path("kb04"))).astype(np.float64); Gs = Gs[np.all((Gs[:, :2] >= lo - 1) & (Gs[:, :2] < hi + 1), 1)]
    G.update(P=P, g=g, s=s, f=f, O=O, survey=Gs, tree=cKDTree(Gs), org=lo - 10.0)
    sw_t = A.SW.t; G["t"] = (sw_t[s] - sw_t[0]).astype(np.float32); G["zsensor"] = O[g, 2].astype(np.float32)
    path = S.interp(A.TS, A.TT, np.arange(A.TS[0], A.TS[-1], 0.5))[:, :3, 3]; path = path[np.isfinite(path[:, 0])]
    near = cKDTree(path).query(Gs, distance_upper_bound=15, workers=-1)[0] < 15; sk = np.floor(Gs[:, :2] / M.TILE).astype(np.int64)
    G["near"] = {q: np.nonzero(near & np.all(sk == q, 1))[0] for q in sqs}; G["near_blk"] = {q: blocks(Gs[G["near"][q]], 10, G["org"]) for q in sqs}
    G["noise"] = rng.normal(0, SIGMA, len(P)).astype(np.float32)
    nsw = len(sw_t); ang = np.radians(rng.normal(0, POSE_R, (nsw, 3))); Rm = np.zeros((nsw, 3, 3))
    from scipy.spatial.transform import Rotation
    Rm[:] = Rotation.from_rotvec(ang).as_matrix(); first = np.full(nsw, -1); first[s[::-1]] = g[::-1]
    C = np.where(first[:, None] >= 0, O[np.maximum(first, 0)], 0.0)
    G["pose"] = dict(R=Rm, t=rng.normal(0, POSE_T, (nsw, 3)), c=C)
    tw = rng.choice(np.unique(s), NW); hd = rng.uniform(0, 2 * np.pi, NW); ph = S.interp(A.TS, A.TT, sw_t[tw])[:, :3, 3]
    G["walkers"] = [dict(t0=float(sw_t[tw[i]] - sw_t[0]), c=ph[i, :2] + rng.normal(0, 4, 2), v=WV * np.array([np.cos(hd[i]), np.sin(hd[i])])) for i in range(NW)]
    # rows per square and level
    dedup = (f & 1) == 0; G.update(dedup=dedup, keyf=np.isin(s, keyframes(np.unique(s))), cntok=count_ok(P, s))
    return sqs, cnt, own_ret, ref_ret, region_


def chapter18_records(runs, tag):
    """Chapter 18's records: from the run directory, or from results/ when Chapter 18 has not been run here."""
    r = Path(runs) / f"ch18/fusion/{tag}/fusion.json"
    return json.loads((r if r.exists() else Path(__file__).resolve().parents[2] / f"results/ch18/fusion/{tag}/fusion.json").read_text())


def main(runs, smoke):
    tag_ = "smoke" if smoke else "full"; root = Path(runs) / "ch20/obs"; out = root / tag_; out.mkdir(parents=True, exist_ok=True)
    nb = 200 if smoke else 2000; rng = np.random.default_rng(2000); A.init(); M.init(out)
    ref18 = chapter18_records(runs, tag_)                             # Chapter 18's records, run copy or results/
    with RunRecord(out, dict(smoke=smoke, levels=LEVELS, conds=CONDS, methods=METHODS, sigma=SIGMA, bias=BIAS, pose=[POSE_T, POSE_R],
                             walkers=[NW, WR, WV, WT], huber=HUBER, keyframe_m=KEYFRAME, min_sweeps=MINSW, resamples=nb),
                   [S.tls_path("kb04"), S.seq_dir("kb04") / "raw/lidar-clouds.zip"]) as rec:
        res = dict(S1=s1()); log("S1", res["S1"])
        sqs, cnt, own_ret, ref_ret, res["region"] = prepare(root, out, smoke, rng, ref18)
        P, s, dedup = G["P"], G["s"], G["dedup"]
        q0 = max(sqs, key=lambda q: cnt.get(q, 0)); r0 = np.nonzero(in_square(q0) & dedup)[0]
        Q = snapped(P[r0].astype(np.float64), G["O"][G["g"][r0]]); okq = np.isfinite(Q[:, 0]); dq = 1e3 * G["tree"].query(Q[okq], workers=-1)[0]
        res["S3"] = dict(returns=int(len(r0)), kept=int(okq.sum()), median_mm=float(np.median(dq)), p90_mm=float(np.percentile(dq, 90)),
                         PASS=bool(np.median(dq) <= 5.0)); log("S3", res["S3"]); del Q, dq
        in_reg = np.any([in_square(q) for q in sqs], 0)
        jobs, sweeps, names = [], {}, CONDS + METHODS
        for name in names:
            for k in LEVELS:
                for j in (range(NOFF) if k == OFFK else (0,)):
                    if j == 0:
                        sweeps[(name, k)] = len(np.unique(s[rows_for(name, k, 0) & in_reg]))
                    jobs += [((name, "huber" if name == "huber" else "mean", k, j), q, False) for q in sqs]
        jobs.append((("real", "mean", 1, 0, "order"), q0, True))
        log("jobs", len(jobs))
        first = [jb for jb in jobs if jb[0][2] == LEVELS[0] and jb[0][3] == 0 and len(jb[0]) == 4]; rest = [jb for jb in jobs if jb not in first]
        heavy = lambda jb: jb[0][2] <= 2 or (jb[0][0] in ("every", "huber") and jb[0][2] <= 4)
        cache = out / "jobs"; cache.mkdir(exist_ok=True); done = []        # one file per finished fusion: a rerun resumes
        def name_of(jb):
            return cache / ("_".join(map(str, jb[0])) + f"_{jb[1][0]}_{jb[1][1]}_{int(jb[2])}.pkl")
        def run(part, workers):
            todo = [jb for jb in part if not name_of(jb).exists()]
            with Pool(workers) as pool:
                for jb, r in zip(todo, pool.imap(job, todo)):
                    name_of(jb).write_bytes(pickle.dumps(r)); log("done", r["tag"], r["square"], r["triangles"], r["seconds"])
            return [pickle.loads(name_of(jb).read_bytes()) for jb in part]
        for part in (first, [jb for jb in rest if not heavy(jb)], [jb for jb in rest if heavy(jb)]):   # sparsest level first
            done += run(part, 1 if part and heavy(part[0]) else WORKERS)
            G["foot"] = {(r["tag"][0], tuple(r["square"])): r["foot"] for r in done if "foot" in r}
        fwd = [r for r in done if r["tag"] == ["real", "mean", "1", "0"] and tuple(r["square"]) == q0]
        rv = [r for r in done if len(r["tag"]) == 5][0]
        # S2 needs the forward key/D: recompute forward in-process for the one square
        f0 = job((("real", "mean", 1, 0, "order"), q0, False))
        res["S2"] = dict(PASS=bool(np.array_equal(f0["key"], rv["key"]) and np.abs(f0["D"] - rv["D"]).max() < 1e-9 and f0["triangles"] == rv["triangles"] == fwd[0]["triangles"]),
                         max_diff_m=float(np.abs(f0["D"] - rv["D"]).max()))
        runs_ = {}
        for r in done:
            if len(r["tag"]) == 4:
                runs_.setdefault((r["tag"][0], int(r["tag"][2]), int(r["tag"][3])), []).append(r)
        lvl_ret = {key: sum(x["own"] for x in v) for key, v in runs_.items()}
        exp_ret = {(nm, k, j): int((rows_for(nm, k, j) & in_reg).sum()) for nm, k, j in runs_ if nm in ("real",) + METHODS}
        tri18 = {tuple(t["tile"]): t["proj"]["triangles"] for t in ref18["tiles"]}
        base = {tuple(r["square"]): r["triangles"] for r in runs_[("real", 1, 0)]}
        res["A1"] = dict(region_returns=own_ret, chapter18=ref_ret, levels_ok=bool(all(lvl_ret[k] == exp_ret[k] for k in exp_ret)),
                         PASS=bool(own_ret == ref_ret and all(lvl_ret[k] == exp_ret[k] for k in exp_ret)))
        wh = sum(r.get("walker_hits", 0) for r in done if r["tag"][0] == "walkers" and r["tag"][2] == "1")
        wl = sum(r.get("walker_longer", 0) for r in done if r["tag"][0] == "walkers")
        res["A2"] = dict(replaced_at_k1=int(wh), not_shorter=int(wl), PASS=bool(wh > 0 and wl == 0))
        res["R1"] = dict(ours={str(q): base[q] for q in sqs}, chapter18={str(q): tri18.get(q) for q in sqs}, PASS=bool(all(base[q] == tri18.get(q) for q in sqs)))
        sm = summarise(runs_, nb, np.random.default_rng(2001))
        sweeps_ = {nm: {k: sweeps[(nm, k)] for k in LEVELS} for nm in names}
        res["curves"] = {nm: curve(sm, nm, sweeps_[nm]) for nm in names}
        sf = summarise(runs_, nb, np.random.default_rng(2001), "hist_f")
        res["curves_footprint"] = {nm: curve(sf, nm, sweeps_[nm]) for nm in names}
        res["sweeps"] = {nm: [sweeps_[nm][k] for k in LEVELS] for nm in names}
        reg_rows = np.nonzero(dedup & in_reg)[0]
        res["attribution"] = attribute(reg_rows, np.random.default_rng(2004), 20_000 if smoke else 1_000_000)
        res["PASS"] = bool(all(res[c]["PASS"] for c in ("S1", "S2", "S3", "A1", "A2", "R1"))); rec.extra["PASS"] = res["PASS"]
        (out / "obs.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "curves"}, indent=1, default=float))


def keyframes(sweeps):
    pos = S.interp(A.TS, A.TT, A.SW.t[sweeps])[:, :3, 3]; keep, last = [], None
    for i, p in zip(sweeps, pos):
        if np.isfinite(p[0]) and (last is None or np.linalg.norm(p - last) >= KEYFRAME):
            keep.append(i); last = p
    return np.array(keep)


def count_ok(P, s):
    """True for returns whose 10 cm voxel holds returns of at least MINSW sweeps."""
    k = A.pack(np.floor(P / 0.10).astype(np.int64)); o = np.lexsort((s, k)); ks, ss = k[o], s[o]
    first = np.r_[True, (ks[1:] != ks[:-1]) | (ss[1:] != ss[:-1])]; vk = ks[first]
    u, inv = np.unique(vk, return_inverse=True); nsw = np.bincount(inv)
    i = np.searchsorted(u, k); return nsw[i] >= MINSW


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
