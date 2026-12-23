"""How far the block bootstrap's error bar can be trusted for two methods run on the same sweeps (Section 13.4).

    python -m labs.ch18.error_bar OUT_DIR replicates WEIGHTS_DIR     # after labs.ch18.weights WEIGHTS_DIR extract
    python -m labs.ch18.error_bar OUT_DIR blocks CH16_DIR            # samples kept by labs.ch16.surfaces (CH16_DIR/samples)
    add --smoke

replicates: the 20 disjoint sets of sweeps of Chapter 13 (position j, j + 20, ...), on the four squares of labs.ch18.weights. From
every set the 5 cm voxel means and the fused mesh of Chapter 18 (projective, weight 1), scored against the survey, and their
difference. The spread of the 20 differences is what another walk through the same place, on the same day, would change. The
bootstrap over 10 m blocks computes an error bar from one set alone. Their ratio is the question.
blocks: the paired errors of Chapter 16's published differences (four surface methods against the voxel means, whole walk) with
blocks of 5, 10, 20 and 40 m. Up to 200,000 samples a square and method and 100,000 survey points a square are scored.

Prediction, written before the first run, from Chapter 13's shifted maps: over 10 m blocks the paired error is larger than the
spread over the replicates, for precision and for recall. For the block sizes: the error grows with the block for at least three
of the four pairs, because Chapter 13 found the hits correlated over about 25 m.
Checks: A1, the 20 sets together hold every return of the squares once. K1, the differences of `blocks` with 10 m blocks agree with
Chapter 16's record to 0.002, which is what scoring a sample of the points allows.
Writes replicates.json and blocks.json.
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.metrics import block_key, paired_boot
from recon3d.pcd import read_pcd, xyz
import labs.ch15.accumulate as A
import labs.ch16.surfaces as M
import labs.ch18.fusion as F
import labs.ch18.weights as W

SETS, TAU, SIDES = 20, 0.05, (5, 10, 20, 40)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def survey(lo, size, margin=0.3):
    a = read_pcd(S.tls_path("kb04")); m = np.ones(len(a), bool)
    for ax, l in zip("xy", lo):
        m &= (a[ax] > l - margin) & (a[ax] < l + size + margin)
    return xyz(a[m]).astype(float)


def near_path(G):
    ts, T = S.tum(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); p = S.interp(ts, T, np.arange(ts[0], ts[-1], 0.5))[:, :3, 3]
    return cKDTree(p[np.isfinite(p[:, 0])]).query(G, distance_upper_bound=15, workers=2)[0] < 15


G = {}


def one_set(j):
    """Hits and blocks of both maps made from the j-th set of sweeps of the square in G."""
    m = G["set"] == j; X = G["X"][m].astype(float); own = G["own"][m]; lo_k, hi_k = G["lo_k"], G["hi_k"]
    key, inv, n = np.unique(A.pack(np.floor(X[own, :3] / F.V).astype(np.int64)), return_inverse=True, return_counts=True)
    pts = np.stack([np.bincount(inv, X[own, i]) for i in range(3)], 1) / n[:, None]
    _, _, _, v, f, _ = F.fuse_tile(X[own], X[~own], lo_k, hi_k, "proj"); rng = np.random.default_rng(100 + j); out = {}
    for name, Y in (("points", pts), ("fused", M.sample(v, f, rng))):
        s = rng.choice(len(Y), min(300_000, len(Y)), replace=False); Ys = Y[s]
        out[name] = dict(h=G["tree"].query(Ys, distance_upper_bound=TAU)[0] < TAU, p=Ys[:, :2].astype(np.float32), share=len(s) / len(Y),
                         r=cKDTree(Y).query(G["Q"], distance_upper_bound=TAU)[0] < TAU)
    return j, int(own.sum()), out


def sums(key, hit, weight, u):
    i = np.searchsorted(u, key); return np.bincount(i, hit * weight, len(u)), np.bincount(i, np.full(len(i), weight), len(u))


def replicates(out, wdir, smoke):
    order = np.unique(np.concatenate([np.unique(np.load(f)) for f in (wdir / "returns").glob("sweep_*.npy")]))
    sets = range(2) if smoke else range(SETS); got, kept, allr, Qs, Qw = {}, 0, 0, [], []
    for num, q in enumerate(W.SQUARES[:1] if smoke else W.SQUARES):
        files = sorted((wdir / "returns").glob(f"{num}_*.npy")); X = np.concatenate([np.load(f) for f in files])
        sw = np.concatenate([np.load(f.with_name("sweep_" + f.name)) for f in files]); lo = np.array(q) * M.TILE
        own = np.all((X[:, :2].astype(float) >= lo) & (X[:, :2].astype(float) < lo + M.TILE), 1)
        g = survey(lo, M.TILE); inside = np.nonzero(np.all((g[:, :2] >= lo + TAU) & (g[:, :2] < lo + M.TILE - TAU), 1) & near_path(g))[0]
        Q = g[np.random.default_rng(num).choice(inside, min(200_000, len(inside)), replace=False)]; Qs.append(Q); Qw.append(len(inside) / len(Q))
        G.update(X=X, set=np.searchsorted(order, sw) % SETS, own=own, tree=cKDTree(g), Q=Q, lo_k=np.round(lo / F.V).astype(np.int64), hi_k=np.round((lo + M.TILE) / F.V).astype(np.int64)); allr += int(own.sum())
        with Pool(3) as pool:
            for j, n, o in pool.imap_unordered(one_set, sets):
                got[num, j] = o; kept += n; log(q, "set", j, n, {k: round(float(v["h"].mean()), 4) for k, v in o.items()})
    nq = len(Qs); res = dict(A1=dict(returns=kept, in_squares=allr, PASS=bool(kept == allr or smoke)), sides={})
    for side in SIDES:
        rows = []
        for j in sets:
            kp = {m: np.concatenate([block_key(got[i, j][m]["p"], side) for i in range(nq)]) for m in ("points", "fused")}; kq = np.concatenate([block_key(Q, side) for Q in Qs])
            u = np.unique(np.concatenate([*kp.values(), kq])); B = np.random.default_rng(j).multinomial(len(u), np.full(len(u), 1 / len(u)), 200 if smoke else 1000); val = {}
            for m in ("points", "fused"):
                h = c = r = t = 0
                for i in range(nq):
                    a = got[i, j][m]; x = sums(block_key(a["p"], side), a["h"], 1 / a["share"], u); h, c = h + x[0], c + x[1]
                    y = sums(block_key(Qs[i], side), a["r"], Qw[i], u); r, t = r + y[0], t + y[1]
                val[m] = (h.sum() / c.sum(), B @ h / (B @ c), r.sum() / t.sum(), B @ r / (B @ t))
            f, p = val["fused"], val["points"]; rows.append((f[0] - p[0], np.nanstd(f[1] - p[1]), f[2] - p[2], np.nanstd(f[3] - p[3])))
        a = np.array(rows); res["sides"][side] = {k: dict(difference=float(a[:, i].mean()), spread_over_sets=float(a[:, i].std(ddof=1)), bootstrap=float(a[:, i + 1].mean()), blocks=int(len(u)),
                                                       ratio=float(a[:, i + 1].mean() / a[:, i].std(ddof=1))) for k, i in (("precision", 0), ("recall", 2))}
    res["prediction_held"] = bool(all(res["sides"][10][k]["ratio"] > 1 for k in ("precision", "recall")))
    (out / "replicates.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


def blocks(out, sdir, smoke):
    names = ("points", "poisson", "poisson_trim", "bpa", "visibility"); tiles = sorted(p.name[:-len("_points.npy")] for p in (sdir / "samples").glob("*_points.npy")); tiles = tiles[:4] if smoke else tiles
    a = read_pcd(S.tls_path("kb04")); lo_all, hi_all = (np.array([float(f(a[x])) for x in "xyz"]) for f in (np.min, np.max))
    P = {m: [] for m in names}; R = {m: [] for m in names}; Qk, Qw = [], []; rng = np.random.default_rng(16)
    for t in tiles:
        k = np.array([int(x) for x in t.split("_")]); lo = k * M.TILE; m = np.ones(len(a), bool)
        for x, l in zip("xy", lo):
            m &= (a[x] > l - 0.3) & (a[x] < l + M.TILE + 0.3)
        s = xyz(a[m]).astype(float); del m
        if len(s) < 100:
            s = np.full((1, 3), 1e6)
        tree = cKDTree(s); inside = np.nonzero(np.all((s[:, :2] >= lo + TAU) & (s[:, :2] < lo + M.TILE - TAU), 1) & near_path(s))[0]
        Q = s[rng.choice(inside, min(100_000, len(inside)), replace=False)] if len(inside) else np.zeros((0, 3)); Qk.append(Q[:, :2]); Qw.append(np.full(len(Q), len(inside) / max(len(Q), 1)))
        for m in names:
            Y = np.load(sdir / "samples" / f"{t}_{m}.npy"); Y = Y[np.all((Y >= lo_all) & (Y <= hi_all), 1)].astype(float)
            i = rng.choice(len(Y), min(200_000, len(Y)), replace=False) if len(Y) else np.zeros(0, int)
            P[m].append((Y[i, :2], tree.query(Y[i], distance_upper_bound=TAU, workers=4)[0] < TAU if len(i) else np.zeros(0, bool), np.full(len(i), len(Y) / max(len(i), 1))))
            R[m].append(cKDTree(Y).query(Q, distance_upper_bound=TAU, workers=4)[0] < TAU if len(Y) and len(Q) else np.zeros(len(Q), bool))
        log(t, len(s), len(Q))
    Qk, Qw = np.concatenate(Qk), np.concatenate(Qw); P = {m: [np.concatenate(x) for x in zip(*v)] for m, v in P.items()}; R = {m: np.concatenate(v) for m, v in R.items()}; res = {}
    for side in SIDES:
        kq = block_key(Qk, side); kp = {m: block_key(P[m][0], side) for m in names}; u = np.unique(np.concatenate([kq, *kp.values()]))
        B = np.r_[np.ones((1, len(u))), np.random.default_rng(1).multinomial(len(u), np.full(len(u), 1 / len(u)), 2000)]; b = lambda k, w: B @ np.bincount(np.searchsorted(u, k), w, len(u))
        p = {m: b(kp[m], P[m][1] * P[m][2]) / b(kp[m], P[m][2]) for m in names}; r = {m: b(kq, R[m] * Qw) / b(kq, Qw) for m in names}
        res[side] = dict(blocks=len(u), pairs={m: dict(precision=float((p[m] - p["points"])[0]), precision_se=float((p[m] - p["points"])[1:].std()), recall=float((r[m] - r["points"])[0]), recall_se=float((r[m] - r["points"])[1:].std())) for m in names[1:]})
    if not smoke:
        ref = json.loads((sdir / "surfaces.json").read_text())["scores"]
        res["K1"] = dict(largest_gap=max(abs(res[10]["pairs"][m][q] - ref[m][q + "_diff"]) for m in names[1:] for q in ("precision", "recall"))); res["K1"]["PASS"] = bool(res["K1"]["largest_gap"] <= 0.002)
    res["prediction_held"] = {q: int(sum(res[40]["pairs"][m][q] > res[5]["pairs"][m][q] for m in names[1:])) >= 3 for q in ("precision_se", "recall_se")}
    (out / "blocks.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; smoke = "--smoke" in sys.argv; tag = "smoke" if smoke else "full"; out = Path(a[0]) / tag; out.mkdir(parents=True, exist_ok=True)
    replicates(out, Path(a[2]) / tag, smoke) if a[1] == "replicates" else blocks(out, Path(a[2]), smoke)
