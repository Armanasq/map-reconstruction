"""Does the unit of the score decide the comparison of Section 16.5? The control has one vote per 5 cm voxel, a mesh one
sample per 4 cm^2 of area. Here every surface of the lab gets both units.

    python -m labs.ch16.units SURFACES_RUN OUT survey
    python -m labs.ch16.units SURFACES_RUN OUT points|poisson|poisson_trim|bpa|visibility
    python -m labs.ch16.units SURFACES_RUN OUT report

SURFACES_RUN is a finished run of labs/ch16/surfaces.py (smoke or full) with its samples/. The stages run one after the
other, each under 4 GB. Precision only: recall gives each survey point one vote whatever the map's unit is.

Units
  votes   one vote per 5 cm voxel that holds a sample, at the mean of its samples, as the control is built
  area    one vote per area. Mesh samples have it already. A voxel of the control gets the weight
          w = min(1, (pi r^2 / h^2) / n), n = voxels within r = 20 cm of it, itself included, h = 5 cm: the voxels in a
          disc of radius r share the disc's area, however many layers they form, and an isolated voxel counts as one
          voxel face, never more
Paired block bootstrap as in surfaces.py: 10 m squares from the same origin, 2,000 resamples, the generator's seed 16.

Written before the first run
  U0 (accounting, against the lab's record) the control's hits equal surfaces.json exactly; from every 5th sample each
     mesh's precision is within 0.002 of the record; samples read equal the record's plus those outside the survey's box
  U1 (known answer, made-up points) the area weights sum to the true area within 10 % for a plane, the same plane as two
     layers 5 cm apart (once, not twice), and a plane tilted by 45 degrees; ten isolated points sum to ten faces
  Decision: "the comparison does not depend on the unit" is supported if every mesh's precision difference to the
     control keeps its sign and its verdict (beyond 1.96 standard errors or not) in votes against votes and in area
     against area. Otherwise the page says which comparisons change
  Expected: trimmed Poisson loses more than 0.02 when its samples become votes, because rough parts fill many voxels
History: with r = 10 cm U1 failed on two layers, 46.5 m^2 for 36. A layer 5 cm away fills only a disc of 8.7 cm inside
the ball, and discs this small hold 9 to 13 lattice points where 12.6 are assumed. The radius became 20 cm, where the
second disc is 19.4 cm wide. U1 still fails on two layers, 41.0 m^2. Suspected: within r of the patch's border half of
the disc is empty, so both layers get the full weight there. U1b, written before its run: counted only more than 0.5 m
from the border, all three areas are within 10 %; then the border is the cause. U1 stays failed as written: at the rim
of a thick wall the weights count both layers
Outcome (full run): U0 passes. The comparison depends on the unit: trimmed Poisson minus the control is -0.016 (se 0.009)
as published, -0.025 (0.009) in votes and +0.048 (0.008) by area. The expectation was wrong, it loses 0.009 as votes
"""
import json, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from labs.ch13.floor import blocks
from labs.ch16.surfaces import METHODS, TAU, TILE, V5, _agg, boot_counts

R_AREA, STRIDE, W_ = 0.20, 5, 2
FULL_DISC = np.pi * R_AREA ** 2 / V5 ** 2


def area_weights(P, at, workers=W_):
    n = cKDTree(P).query_ball_point(at, R_AREA, return_length=True, workers=workers)
    return np.minimum(1.0, FULL_DISC / n)


def voxel_means(X):
    k = np.floor(X / V5).astype(np.int64); k -= k.min(0); s = k.max(0) + 1
    _, inv = np.unique((k[:, 0] * s[1] + k[:, 1]) * s[2] + k[:, 2], return_inverse=True); n = np.bincount(inv)
    return np.stack([np.bincount(inv, X[:, j]) for j in range(3)], 1) / n[:, None]


def known_answers():
    rng = np.random.default_rng(16); L = 6.0; out = {}
    xy = rng.uniform(0, L, (int(L * L / 1e-4), 2)); flat = np.c_[xy, np.full(len(xy), 0.02)] + rng.normal(0, 0.003, (len(xy), 3))
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4); tilt = flat @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    for name, X in (("plane", flat), ("two_layers", np.r_[flat, flat + [0, 0, 0.05]]), ("tilted_45", tilt)):
        V = voxel_means(X); out[name] = dict(voxels=len(V), area_true=L * L, area_from_weights=float(V5 ** 2 * area_weights(V, V).sum()), area_one_vote=len(V) * V5 ** 2)
        U = V @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]) if name == "tilted_45" else V; inner = np.all((U[:, :2] > 0.5) & (U[:, :2] < L - 0.5), 1)
        out[name]["inner_ratio"] = float(V5 ** 2 * area_weights(V, V)[inner].sum() / (L - 1) ** 2)
    P = np.arange(10)[:, None] * [1.0, 0, 0]; out["isolated_faces"] = float(area_weights(P, P).sum())
    out["PASS"] = bool(all(abs(out[k]["area_from_weights"] / (L * L) - 1) < 0.10 for k in ("plane", "two_layers", "tilted_45")) and abs(out["isolated_faces"] - 10) < 1e-9)
    out["U1b_PASS"] = bool(all(abs(out[k]["inner_ratio"] - 1) < 0.10 for k in ("plane", "two_layers", "tilted_45"))); return out


def survey(out):
    """The survey cut into the lab's tiles, and the origin of the bootstrap's squares: the corner of the survey within
    15 m of the path."""
    from recon3d import spires as S
    from recon3d.pcd import read_pcd
    ts, T = S.tum(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    path = S.interp(ts, T, np.arange(ts[0], ts[-1], 0.5))[:, :3, 3]; tp = cKDTree(path[np.isfinite(path[:, 0])])
    a = read_pcd(S.tls_path("kb04")); d = out.parent / "survey"; d.mkdir(parents=True, exist_ok=True); part = {}; org = []; lo, hi = [], []
    for c in range(0, len(a), 4_000_000):
        b = a[c:c + 4_000_000]; X = np.stack([b["x"], b["y"], b["z"]], 1); lo.append(X.min(0)); hi.append(X.max(0))
        near = tp.query(X.astype(np.float64), distance_upper_bound=15, workers=W_)[0] < 15
        if near.any(): org.append(X[near, :2].min(0))
        k = np.floor(X[:, :2] / TILE).astype(np.int64); o = np.lexsort((k[:, 1], k[:, 0])); k, X = k[o], X[o]
        cut = np.r_[0, np.nonzero(np.any(np.diff(k, axis=0) != 0, 1))[0] + 1, len(k)]
        for i, j in zip(cut[:-1], cut[1:]): part.setdefault(tuple(k[i].tolist()), []).append(X[i:j])
    n = 0
    for k, v in part.items():
        X = np.concatenate(v); n += len(X); np.save(d / f"{k[0]}_{k[1]}.npy", X)
    info = dict(points=n, origin=np.min(org, 0).astype(float).tolist(), low=np.min(lo, 0).astype(float).tolist(), high=np.max(hi, 0).astype(float).tolist())
    assert n == len(a); (d / "info.json").write_text(json.dumps(info)); print(info)


def around(folder, k, margin, suffix=""):
    """Points of tile k and of its neighbours within `margin` of it."""
    lo, hi = np.array(k) * TILE - margin, (np.array(k) + 1) * TILE + margin; out = [np.zeros((0, 3), np.float32)]
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            f = folder / f"{k[0] + i}_{k[1] + j}{suffix}.npy"
            if f.exists():
                X = np.load(f, mmap_mode="r"); X = np.asarray(X); out.append(X[np.all((X[:, :2] >= lo) & (X[:, :2] < hi), 1)])
    return np.concatenate(out).astype(np.float64)


def stage(run, out, mth):
    d = out.parent / "survey"; info = json.loads((d / "info.json").read_text()); low, high, org = (np.array(info[k]) for k in ("low", "high", "origin"))
    files = sorted((run / "samples").glob(f"*_{mth}.npy")); files = [f for f in files if f.name.count("_") == 2 + mth.count("_")]
    box, count = {}, 0
    for f in files:
        X = np.load(f, mmap_mode="r"); count += len(X)
        if len(X): X = np.asarray(X); box[f] = (np.floor(X[:, :2].min(0) / TILE).astype(int), np.floor(X[:, :2].max(0) / TILE).astype(int))
    load = lru_cache(4)(lambda f: np.load(f)); S = {u: [] for u in ("samples", "votes", "area")}; bands = np.zeros((2, 6)); n_out = 0
    tiles = sorted({(int(i), int(j)) for a, b in box.values() for i in range(a[0], b[0] + 1) for j in range(a[1], b[1] + 1)})
    for k in tiles:
        X = [load(f) for f, (a, b) in box.items() if a[0] <= k[0] <= b[0] and a[1] <= k[1] <= b[1]]
        X = [x[np.all(np.floor(x[:, :2] / TILE).astype(np.int64) == k, 1)] for x in X]; X = np.concatenate(X).astype(np.float64)
        if not len(X): continue
        inside = np.all((X >= low) & (X <= high), 1); n_out += int((~inside).sum()); X = X[inside]
        if not len(X): continue
        G = around(d, k, 1.0 if mth == "points" else TAU); tg = cKDTree(G) if len(G) else None
        far = lambda Q, b: tg.query(Q, distance_upper_bound=b, workers=W_)[0] if tg is not None else np.full(len(Q), np.inf)
        if mth == "points":                                                  # already one per voxel
            e = far(X, 1.0); hit = e < TAU; w = area_weights(around(run / "samples", k, R_AREA, "_points"), X); b = blocks(X, 10, org)
            S["samples"].append(_agg(b, hit)); S["votes"].append(_agg(b, hit)); u, h, _ = _agg(b, hit * w); S["area"].append((u, h, np.bincount(np.searchsorted(u, b), w)))
            j = np.digitize(e, (0.05, 0.10, 0.20, 0.50, 1.0)); bands += np.stack([np.bincount(j, None, 6), np.bincount(j, w, 6)])
        else:
            Y = X[::STRIDE]; a = _agg(blocks(Y, 10, org), far(Y, TAU) < TAU); S["samples"].append(a); S["area"].append(a)
            V = voxel_means(X); S["votes"].append(_agg(blocks(V, 10, org), far(V, TAU) < TAU))
        print(k, len(X), flush=True)
    A = {}
    for u, parts in S.items():
        k = np.concatenate([p[0] for p in parts]); q, inv = np.unique(k, return_inverse=True)
        A[u] = np.stack([q, np.bincount(inv, np.concatenate([p[1] for p in parts])), np.bincount(inv, np.concatenate([p[2] for p in parts]))])
    np.savez(out / f"{mth}.npz", bands=bands, count=count, outside=n_out, **A); print(mth, {u: float(a[1].sum() / a[2].sum()) for u, a in A.items()})


def report(run, out):
    rec = json.loads((run / "surfaces.json").read_text())["scores"]; Z = {m: dict(np.load(out / f"{m}.npz")) for m in METHODS}; nb = 2000
    res = dict(U1=known_answers(), U0={}, precision={}, resamples=nb)
    for m in METHODS:
        a = Z[m]["samples"]; p = a[1].sum() / a[2].sum(); r = rec[m]
        res["U0"][m] = dict(record=r["precision"], here=float(p), hits=int(a[1].sum()), read=int(Z[m]["count"]), outside=int(Z[m]["outside"]),
                            ok=bool((abs(p - r["precision"]) < (1e-12 if m == "points" else 0.002)) and int(Z[m]["count"]) == r["samples"] + r["outside_survey_box"]))
    res["U0"]["PASS"] = all(v["ok"] for v in res["U0"].values())
    for name, um, uc in (("as published", "samples", "samples"), ("votes", "votes", "votes"), ("area", "area", "area")):
        sets = [(Z[m][uc if m == "points" else um][0].astype(np.int64), *Z[m][uc if m == "points" else um][1:]) for m in METHODS]
        B = boot_counts(sets, nb, np.random.default_rng(16)); pt = [s[1].sum() / s[2].sum() for s in sets]
        res["precision"][name] = {m: dict(precision=float(pt[i]), units=float(sets[i][2].sum())) | ({} if i == 0 else dict(diff=float(pt[i] - pt[0]), se=float((B[i] - B[0]).std()),
                                  verdict="differs" if abs(pt[i] - pt[0]) > 1.96 * (B[i] - B[0]).std() else "undecided")) for i, m in enumerate(METHODS)}
    pub = res["precision"]["as published"]
    res["changes"] = [(u, m) for u in ("votes", "area") for m in METHODS[1:] if (res["precision"][u][m]["verdict"], res["precision"][u][m]["diff"] > 0) != (pub[m]["verdict"], pub[m]["diff"] > 0)]
    b = Z["points"]["bands"]; res["control_distance"] = dict(edges_m=[0.05, 0.10, 0.20, 0.50, 1.0], votes=(b[0] / b[0].sum()).tolist(), area=(b[1] / b[1].sum()).tolist())
    res["PASS"] = bool(res["U0"]["PASS"] and res["U1"]["PASS"] and res["U1"]["U1b_PASS"]); (out / "units.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    run, out, what = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]; out.mkdir(parents=True, exist_ok=True)
    survey(out) if what == "survey" else report(run, out) if what == "report" else stage(run, out, what)
