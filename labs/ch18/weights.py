"""Chapter 18, second lab: what a return should count, where the band ends, and how few returns make a surface.

    python -m labs.ch18.weights OUT_DIR extract            # returns of the four squares, one pass over the recording
    python -m labs.ch18.weights OUT_DIR square N           # N = 0..3: fuse, mesh and score one square
    python -m labs.ch18.weights OUT_DIR report             # curves with paired errors, recall by slant
    add --smoke to each for every 100th sweep

Subset, stated before the first run: the four 25 m squares of Keble College 04 with the most returns (Chapter 20's region,
a rule that reads no survey), all sweeps, 73,859,403 returns. Their scores are not those of the whole walk.

Maps, all from the same returns (Section 18.3 and 18.4). c is the cosine between a return's beam and the normal of the
surface where it ends; the normal comes from the 20 nearest 5 cm voxel means of the returns themselves.
  points      Chapter 16's 5 cm voxel means, the control; the count of a point is the number of its returns
  equal       Chapter 18's projective fusion, weight 1
  cos, cos2   each update counts c, or c^2
  fade        weight 1 down to 5 cm behind the surface, then falling to 0 at 15 cm
  cos2fade    both
  band        distances measured along the normal (the projective distance times c) and a band of 15 cm along the normal,
              so that a grazing beam is followed as deep as a steep one, up to 1.5 m along the beam. Weight 1 on these
              distances puts the zero where `cos` puts it, so band against cos changes the band alone
Curves: a triangle stays if every voxel that carries it received at least m updates, a control point if it holds at least m
returns. The maps for growing m are nested, so each sample and each survey point is scored once.
Recall by slant: for a survey point, the largest c, measured with the normal of the survey, among the returns in the
5 cm voxels whose mean lies within 7.5 cm of it. The survey is used here and for the scores, nowhere else.
Error bars: Chapter 13's paired bootstrap over 10 m blocks, 2,000 draws. The region has 25 to 36 such blocks and only four
that are 25 m apart, so an error bar here is less certain than over the walk.

Answerability, written before the module: Chapter 18's paired errors over the walk, 0.0086 in precision and 0.0048 in recall
against the control, grow by about sqrt(202.7 / 73.9) = 1.7 here. Detectable: 0.04 in precision and 0.02 in recall against the
control; between two fusions of the same returns about 0.001. The loss of recall in question is 0.063.

Checks, written before the first run:
 R1 (reproduction) `equal` has, square by square, the triangles of results/ch18/fusion/full/fusion.json; on the smoke run, those
    of labs.ch18.fusion.fuse_tile on the same returns
 A1 (accounting) the returns of the four squares are Chapter 18's 73,859,403 (full run)
 N1 (nesting) precision samples and recalled survey points only fall as m grows
Predictions, not checks, written before the first run:
 P1 cos2 against equal changes precision by less than 0.01 and recall by less than 0.005
 P2 at the recall of `equal` with m = 1, the control thinned by its counts is more precise than `equal`: no minimum weight
    can win back recall that the mesh lost already
 P3 if the band explains the loss of recall, then (a) at least half of the survey points that the control recalls and `equal`
    does not were never seen steeper than 80 degrees, and (b) `band` recovers at least half of the loss that `cos` has
 P4 fade lowers precision or recall by less than 0.005 (few walls here are seen from both sides)
Outcome of the full run: A1 failed by 2 returns, 73,859,405; Chapter 20 found the same 2 and their cause (labs/ch20/diag_a1.py: the
square is chosen from float32 coordinates here, from float64 ones in Chapter 16). P1 and P3 failed, P2 and P4 held.
Writes square_N.npz and report.json.
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord
from recon3d.tsdf import facing, fade
from recon3d.metrics import block_key, paired_boot, detectable
import labs.ch15.accumulate as A
import labs.ch16.surfaces as M
import labs.ch18.fusion as F
from labs.ch17.carve import ray_keys

SQUARES = ((-2, -1), (-2, 0), (-1, -1), (-1, 0))
V, TRUNC, SHELF, HALO, TAU, REACH = F.V, F.TRUNC, 0.05, F.HALO, 0.05, 1.5
LEAST = np.array([1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300, 500, 800, 1200, 2000])
MAPS = ("points", "equal", "cos", "cos2", "fade", "cos2fade", "band")
SLANT = np.array([0, 45, 60, 70, 75, 80, 83, 86, 90])
NS, NP = 1_000_000, 1_500_000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- returns
def part(job):
    """The returns of some sweeps that end in a square or its halo, as float32 rows x, y, z, ox, oy, oz per square."""
    out, cid, idx = job; got = {q: [] for q in SQUARES}; who = {q: [] for q in SQUARES}
    for i in idx:
        a = A.SW[i]; d = S.deskew(a[~S.dual_duplicate_mask(a)], A.TS, A.TT)
        for q in SQUARES:
            lo = np.array(q) * M.TILE; m = np.all((d["p"][:, :2] >= lo - HALO) & (d["p"][:, :2] < lo + M.TILE + HALO), 1)
            got[q].append(np.c_[d["p"][m], d["o"][m]].astype(np.float32)); who[q].append(np.full(m.sum(), i, np.int32))
    for n, q in enumerate(SQUARES):
        np.save(out / "returns" / f"{n}_{cid:04d}.npy", np.concatenate(got[q])); np.save(out / "returns" / f"sweep_{n}_{cid:04d}.npy", np.concatenate(who[q]))
    return cid


def extract(out, smoke):
    A.init(); (out / "returns").mkdir(parents=True, exist_ok=True); SW, TS, TT = A.SW, A.TS, A.TT
    cov = np.nonzero(np.isfinite(S.interp(TS, TT, SW.t)[:, 0, 0]) & np.isfinite(S.interp(TS, TT, SW.t + 0.11)[:, 0, 0]))[0]
    cov = cov[::100] if smoke else cov
    jobs = [(out, k, c.tolist()) for k, c in enumerate(np.array_split(cov, max(len(cov) // 40, 1)))]
    with Pool(4, initializer=A.init) as pool:
        for c in pool.imap_unordered(part, jobs):
            if c % 20 == 0:
                log("sweeps", c, "/", len(jobs))
    print(len(cov), "sweeps")


# ---------------------------------------------------------------- fusion
def updates_normal(o, p, c):
    """As F.updates with the projective distance, but distance and band are measured along the surface normal."""
    rho = np.linalg.norm(p - o, axis=1); u = (p - o) / rho[:, None]; half = np.minimum(TRUNC / np.maximum(c, 1e-9), REACH)[:, None]
    a, b = p - np.minimum(half, 0.9 * rho[:, None]) * u, p + half * u
    k, r = ray_keys(a, b, V); k = np.r_[k, np.floor(b / V).astype(np.int64)]; r = np.r_[r, np.arange(len(p))]
    d = (rho[r] - np.einsum("ij,ij->i", (k + 0.5) * V - o[r], u[r])) * c[r]; keep = d > -TRUNC
    return k[keep], np.minimum(d[keep], TRUNC), r[keep]


def merge(parts):
    k = np.concatenate([x[0] for x in parts]); s = np.concatenate([x[1] for x in parts]); u, inv = np.unique(k, return_inverse=True)
    return u, np.stack([np.bincount(inv, s[:, j], len(u)) for j in range(s.shape[1])], 1)


def fields(O, P, C, lo_k, hi_k, chunk=500_000):
    """{map: (keys, D, W, number of updates)} from one pass over the returns."""
    a, b = [], []
    for c0 in range(0, len(P), chunk):
        o, p, c = O[c0:c0 + chunk].astype(float), P[c0:c0 + chunk].astype(float), C[c0:c0 + chunk].astype(float)
        k, d, r = F.updates(o, p, "proj"); m = np.all((k[:, :2] >= lo_k) & (k[:, :2] < hi_k), 1); k, d, c_ = k[m], d[m], c[r[m]]
        f = fade(d, TRUNC, SHELF); w = np.stack([np.ones(len(d)), c_, c_ ** 2, f, c_ ** 2 * f], 1)
        a.append(merge([(A.pack(k), np.c_[w, w * d[:, None]])]))
        k, d, r = updates_normal(o, p, c); m = np.all((k[:, :2] >= lo_k) & (k[:, :2] < hi_k), 1); k, d = k[m], d[m]
        b.append(merge([(A.pack(k), np.c_[np.ones(len(d)), d])]))
        if len(a) > 6:
            a, b = [merge(a)], [merge(b)]
    (k, s), (kb, sb) = merge(a), merge(b); out = {}
    for j, name in enumerate(("equal", "cos", "cos2", "fade", "cos2fade")):
        ok = s[:, j] > 0; out[name] = k[ok], s[ok, 5 + j] / s[ok, j], s[ok, j], s[ok, 0]
    out["band"] = kb, sb[:, 1] / sb[:, 0], sb[:, 0], sb[:, 0]
    return out


def carried_by(v, f, key, n):
    """For every triangle the smallest number of updates n among the voxels its vertices lie between."""
    g = v.astype(float) / V - 0.5; a, b = np.floor(g + 1e-3).astype(np.int64), np.ceil(g - 1e-3).astype(np.int64)
    look = lambda k: n[np.searchsorted(key, A.pack(k))]
    return np.minimum(look(a), look(b))[f].min(1)


def samples(v, f, n, rng):
    """One point per 4 cm^2 of triangle on average, as M.sample, with the count of its triangle."""
    a, b, c = (v[f[:, j]].astype(float) for j in range(3)); area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    t = np.repeat(np.arange(len(f)), np.floor(area / M.SPACING ** 2 + rng.random(len(f))).astype(np.int64))
    x, y = rng.random(len(t)), rng.random(len(t)); far = x + y > 1; x[far], y[far] = 1 - x[far], 1 - y[far]
    return (a[t] + x[:, None] * (b[t] - a[t]) + y[:, None] * (c[t] - a[t])).astype(np.float32), n[t]


def level(n):
    """How many of the minimum counts in LEAST the count n reaches: 0 for none."""
    return np.searchsorted(LEAST, n, "right").astype(np.int8)


def reached(q, X, lev):
    """For each point q the highest level among the map points X within TAU of it, 0 if there is none."""
    out = np.zeros(len(q), np.int8); todo = np.arange(len(q))
    for m in range(len(LEAST), 0, -1):
        s = lev >= m
        if s.any() and len(todo):
            hit = cKDTree(X[s]).query(q[todo], distance_upper_bound=TAU, workers=4)[0] < TAU; out[todo[hit]] = m; todo = todo[~hit]
    return out


def survey_normals(tree, G, q, chunk=400_000):
    """Normal of the plane through the 16 survey points nearest to each q within 10 cm; NaN with fewer than 6."""
    N = np.full((len(q), 3), np.nan)
    for c0 in range(0, len(q), chunk):
        d, i = tree.query(q[c0:c0 + chunk], k=16, distance_upper_bound=0.10, workers=4); near = np.isfinite(d); ok = near.sum(1) >= 6
        near, i = near[ok], i[ok]; X = G[np.where(near, i, i[:, :1])]; w = near[..., None]; Y = (X - ((X * w).sum(1) / w.sum(1))[:, None]) * w
        N[np.nonzero(ok)[0] + c0] = np.linalg.eigh(np.einsum("nki,nkj->nij", Y, Y))[1][:, :, 0]
    return N


# ---------------------------------------------------------------- one square
def square(out, num, smoke):
    q = SQUARES[num]; lo = np.array(q) * M.TILE; hi = lo + M.TILE; lo_k, hi_k = np.round(lo / V).astype(np.int64), np.round(hi / V).astype(np.int64)
    X = np.concatenate([np.load(f) for f in sorted((out / "returns").glob(f"{num}_*.npy"))]); P, O = X[:, :3], X[:, 3:]
    own = np.all((P[:, :2].astype(float) >= lo) & (P[:, :2].astype(float) < hi), 1); res = dict(square=q, returns=int(own.sum())); log(q, len(P), own.sum())
    # the control, with the halo for the normals
    key, inv, n = np.unique(A.pack(np.floor(P.astype(float) / V).astype(np.int64)), return_inverse=True, return_counts=True)
    mean = lambda Y: np.stack([np.bincount(inv, Y[:, j]) for j in range(3)], 1) / n[:, None]
    c5, o5 = mean(P), mean(O); N = np.asarray(M.normals(c5, o5).normals)
    C = np.concatenate([facing(O[i:i + 2_000_000].astype(float), P[i:i + 2_000_000].astype(float), N[inv[i:i + 2_000_000]]) for i in range(0, len(P), 2_000_000)]).astype(np.float32)
    log("slants")
    # the survey: only to score
    a = read_pcd(S.tls_path("kb04")); m = np.ones(len(a), bool); zlo, zhi = float(a["z"].min()), float(a["z"].max())
    for ax, l in zip("xy", lo):
        m &= (a[ax] > l - 0.3) & (a[ax] < l + M.TILE + 0.3)
    G = xyz(a[m]).astype(float); del a, m; tree = cKDTree(G)
    path = S.interp(A.TS, A.TT, np.arange(A.TS[0], A.TS[-1], 0.5))[:, :3, 3]; path = path[np.isfinite(path[:, 0])]
    inside = np.all((G[:, :2] >= lo + TAU) & (G[:, :2] < hi - TAU), 1) & (cKDTree(path).query(G, distance_upper_bound=15, workers=4)[0] < 15)
    rng = np.random.default_rng(1800 + num); pick = np.nonzero(inside)[0]; res["survey_near_path"] = int(len(pick))
    Q = G[np.sort(rng.choice(pick, min(NS, len(pick)), replace=False))]
    # the best slant and the number of returns near each survey point
    ns = survey_normals(tree, G, c5); best = np.zeros(len(key))
    for i in range(0, len(P), 2_000_000):
        s = slice(i, i + 2_000_000); f = facing(O[s].astype(float), P[s].astype(float), ns[inv[s]]); np.maximum.at(best, inv[s], np.nan_to_num(f, nan=0.0))
    d, i = cKDTree(c5).query(Q, k=8, distance_upper_bound=0.075, workers=4); ok = np.isfinite(d); i = np.where(ok, i, 0)
    save = dict(q_block=block_key(Q), q_best=np.where(ok, best[i], 0).max(1).astype(np.float32), q_returns=np.where(ok, n[i], 0).sum(1).astype(np.int32),
                q_flat=np.abs(survey_normals(tree, G, Q)[:, 2]).astype(np.float32)); log("survey")
    fld = fields(O, P, C, lo_k - 1, hi_k + 1); log("fused")
    if smoke:
        Y = X.astype(float); lab = len(F.fuse_tile(Y[own], Y[~own], lo_k, hi_k, "proj")[4])
    else:
        lab = {tuple(t["tile"]): t["proj"]["triangles"] for t in json.loads(Path("results/ch18/fusion/full/fusion.json").read_text())["tiles"]}[q]
    del X, P, O, C, inv
    core = np.all((c5[:, :2] >= lo) & (c5[:, :2] < hi), 1); res["maps"] = {}
    for name in MAPS:
        if name == "points":
            Y, cnt = c5[core].astype(np.float32), n[core]; res["maps"][name] = dict(points=int(len(Y)))
        else:
            k, D, W, cn = fld.pop(name); v, f = F.mesh(k, D, W, lo_k, hi_k); Y, cnt = samples(v, f, carried_by(v, f, k, cn), rng)
            res["maps"][name] = dict(voxels=int(len(k)), triangles=int(len(f)), samples=int(len(Y)))
            if name == "equal":
                res["R1"] = dict(ours=int(len(f)), lab=int(lab), PASS=bool(len(f) == lab))
        lev = level(cnt); save[f"{name}_r"] = reached(Q, Y, lev)
        sub = np.sort(rng.choice(len(Y), min(NP, len(Y)), replace=False)); sub = sub[(Y[sub, 2] >= zlo) & (Y[sub, 2] <= zhi)]
        save[f"{name}_l"], save[f"{name}_b"] = lev[sub], block_key(Y[sub]).astype(np.int64)
        save[f"{name}_h"] = tree.query(Y[sub], distance_upper_bound=TAU, workers=4)[0] < TAU; save[f"{name}_share"] = len(sub) / len(Y)
        log(name, res["maps"][name], round(float(save[f"{name}_h"].mean()), 4), round(float((save[f"{name}_r"] > 0).mean()), 4))
    save["info"] = json.dumps(res); np.savez(out / f"square_{num}.npz", **save); print(json.dumps(res))


# ---------------------------------------------------------------- report
def curves(Z, nb):
    """{map: (precision, recall)} per minimum count, arrays (len(LEAST), 1 + nb): the value, then the bootstrap draws.

    A square contributes to precision in proportion to its samples, to recall in proportion to its survey points."""
    Pn, out = {}, {}
    u = np.unique(np.concatenate([z["q_block"] for z in Z] + [z[f"{m}_b"] for z in Z for m in MAPS]))
    W = np.r_[np.ones((1, len(u))), np.random.default_rng(13).multinomial(len(u), np.full(len(u), 1 / len(u)), nb)]; L = len(LEAST)
    def tail(block, lev, w):                                                    # sums per block over levels >= 1..L
        t = np.bincount(np.searchsorted(u, block) * (L + 1) + lev, w, len(u) * (L + 1)).reshape(len(u), L + 1)
        return np.cumsum(t[:, ::-1], 1)[:, ::-1][:, 1:]
    r_all = sum(np.bincount(np.searchsorted(u, z["q_block"]), np.full(len(z["q_block"]), z["q_w"]), len(u)) for z in Z)
    for m in MAPS:
        n = sum(tail(z[f"{m}_b"], z[f"{m}_l"], np.full(len(z[f"{m}_l"]), 1 / z[f"{m}_share"])) for z in Z)
        h = sum(tail(z[f"{m}_b"], z[f"{m}_l"], z[f"{m}_h"] / z[f"{m}_share"]) for z in Z)
        r = sum(tail(z["q_block"], z[f"{m}_r"], np.full(len(z["q_block"]), z["q_w"])) for z in Z)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[m] = (W @ h / (W @ n)).T, (W @ r / (W @ r_all)[:, None]).T
    return out, len(u)


def at_recall(curve, target):
    """Precision of a curve where its recall falls to `target`, by straight lines between its points; NaN if it starts below."""
    p, r = curve; out = np.full(p.shape[1], np.nan)
    for j in range(p.shape[1]):
        ok = np.isfinite(p[:, j]); x, y = r[ok, j][::-1], p[ok, j][::-1]
        if x[0] <= target[j] <= x[-1]:
            out[j] = np.interp(target[j], x, y)
    return out


def report(out, smoke):
    nb = 200 if smoke else 2000; Z = []
    for i in range(len(SQUARES)):
        z = dict(np.load(out / f"square_{i}.npz")); z["info"] = json.loads(str(z["info"])); z["q_w"] = z["info"]["survey_near_path"] / len(z["q_block"]); Z.append(z)
    cv, blocks = curves(Z, nb); info = [z["info"] for z in Z]; se = lambda x: float(np.std(x[1:][np.isfinite(x[1:])])) if np.isfinite(x[1:]).any() else None
    res = dict(blocks=blocks, squares=info, least=LEAST.tolist(), R1=dict(PASS=all(i["R1"]["PASS"] for i in info)))
    n = sum(i["returns"] for i in info); res["A1"] = dict(returns=n, expected=None if smoke else 73_859_403, PASS=bool(smoke or n == 73_859_403))
    res["curves"] = {m: dict(precision=p[:, 0].round(5).tolist(), recall=r[:, 0].round(5).tolist(), precision_se=[se(x) for x in p], recall_se=[se(x) for x in r]) for m, (p, r) in cv.items()}
    res["N1"] = dict(PASS=all(bool(np.all(np.diff(r[:, 0]) <= 0)) for _, r in cv.values()))
    d = {}
    for a, b in [(m, "points") for m in MAPS[1:]] + [("cos", "equal"), ("cos2", "equal"), ("fade", "equal"), ("cos2fade", "equal"), ("band", "cos")]:
        x, y = cv[a][0][0] - cv[b][0][0], cv[a][1][0] - cv[b][1][0]
        d[f"{a}-{b}"] = dict(precision=float(x[0]), precision_se=se(x), recall=float(y[0]), recall_se=se(y), detectable=[detectable(se(x)), detectable(se(y))])
    res["at_m1"] = d; res["at_equal_recall"] = {}
    top = np.minimum.reduce([cv[m][1][0] for m in MAPS])                    # the highest recall that every map reaches
    for loss in (0.0, 0.02, 0.05, 0.10, 0.20, 0.30):
        P = {m: at_recall(cv[m], top - loss) for m in MAPS}
        res["at_equal_recall"][f"{loss:.2f}"] = dict(recall=float(top[0] - loss), **{m: dict(precision=float(P[m][0]), minus_points=float(P[m][0] - P["points"][0]), se=se(P[m] - P["points"]),
                                                         draws_ahead=float(np.mean((P[m] - P["points"])[1:][np.isfinite((P[m] - P["points"])[1:])] > 0)) if np.isfinite((P[m] - P["points"])[1:]).any() else None) for m in MAPS})
    # added after the first full report, which showed `fade` ahead at the common recalls: the voxel means at the recall a map has
    # with nothing removed, and at fixed recalls. `draws` is the share of the bootstrap draws in which both curves reach the recall
    res["at_own_recall"], res["at_fixed_recall"] = {}, {}
    pair = lambda x: dict(minus_points=float(x[0]), se=se(x), draws=float(np.isfinite(x[1:]).mean()))
    for m in MAPS[1:]:
        q = at_recall(cv["points"], cv[m][1][0]); res["at_own_recall"][m] = dict(recall=float(cv[m][1][0, 0]), precision=float(cv[m][0][0, 0]), points=float(q[0]), **pair(cv[m][0][0] - q))
    for t in (0.80, 0.82, 0.84, 0.85, 0.86, 0.87, 0.88):
        P = {m: at_recall(cv[m], np.full(nb + 1, t)) for m in MAPS}
        res["at_fixed_recall"][f"{t:.2f}"] = dict(points=float(P["points"][0]), **{m: dict(precision=float(P[m][0]), **pair(P[m] - P["points"])) for m in MAPS[1:] if np.isfinite(P[m][0])})
    # recall by best slant
    w = np.concatenate([np.full(len(z["q_block"]), z["q_w"]) for z in Z]); cat = lambda k: np.concatenate([z[k] for z in Z])
    ang = np.degrees(np.arccos(np.clip(cat("q_best"), 0, 1))); seen = cat("q_returns") > 0; bins = np.digitize(ang, SLANT[1:-1]); kept = {m: cat(f"{m}_r") > 0 for m in MAPS}
    rows = []
    lost = kept["points"] & ~kept["equal"]
    for b in range(len(SLANT) - 1):
        s = (bins == b) & seen; rows.append(dict(slant=[int(SLANT[b]), int(SLANT[b + 1])], share_of_survey=float(w[s].sum() / w.sum()), median_returns=float(np.median(cat("q_returns")[s])) if s.any() else None,
             share_of_lost=float(w[s & lost].sum() / w[lost].sum()), **{m: float(w[s & kept[m]].sum() / max(w[s].sum(), 1e-9)) for m in MAPS}))
    res["by_slant"] = rows; res["lost_seen_by_nobody_near"] = float(w[lost & ~seen].sum() / w[lost].sum())
    few = [0, 1, 2, 3, 5, 10, 20, 50, 100, 1 << 30]; nr = cat("q_returns"); res["by_returns"] = []
    for a, b in zip(few[:-1], few[1:]):
        s = (nr >= a) & (nr < b); res["by_returns"].append(dict(returns=[a, b], share_of_survey=float(w[s].sum() / w.sum()), share_of_lost=float(w[s & lost].sum() / w[lost].sum()), **{m: float(w[s & kept[m]].sum() / max(w[s].sum(), 1e-9)) for m in ("points", "equal", "band")}))
    lc = d["cos-points"]["recall"]; P3a = float(w[lost & (ang > 80)].sum() / w[lost].sum()); P3b = float(1 - d["band-points"]["recall"] / lc)
    thin = at_recall(cv["points"], cv["equal"][1][0]); e = dict(points=float(thin[0]), equal=float(cv["equal"][0][0, 0]), se=se(cv["equal"][0][0] - thin))
    res["predictions"] = dict(P1=bool(abs(d["cos2-equal"]["precision"]) < .01 and abs(d["cos2-equal"]["recall"]) < .005), P2=dict(**e, held=bool(e["points"] > e["equal"])),
                              P3a=dict(share=P3a, held=P3a >= .5), P3b=dict(recovered=P3b, held=P3b >= .5), P4=bool(d["fade-equal"]["precision"] > -.005 and d["fade-equal"]["recall"] > -.005))
    res["PASS"] = bool(res["R1"]["PASS"] and res["A1"]["PASS"] and res["N1"]["PASS"])
    with RunRecord(out, dict(smoke=smoke, squares=SQUARES, least=LEAST.tolist(), resamples=nb), [S.tls_path("kb04"), S.seq_dir("kb04") / "raw/lidar-clouds.zip"]) as rec:
        rec.extra["PASS"] = res["PASS"]; (out / "report.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; smoke = "--smoke" in sys.argv; out = Path(a[0]) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True)
    if a[1] == "extract":
        extract(out, smoke)
    elif a[1] == "square":
        A.init(); square(out, int(a[2]), smoke)
    else:
        report(out, smoke)
