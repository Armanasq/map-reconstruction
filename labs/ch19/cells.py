"""Chapter 19, lab: how far the mesh is from the survey in the eight cells of the catalogue, by height, and the pictures of Section 19.5.

    python -W error -m labs.ch19.cells RUNS_DIR [--smoke]              measure; writes RUNS_DIR/ch19/cells/{smoke,full}/
    python -W error -m labs.ch19.cells RUNS_DIR --draw ASSETS_DIR      draw from what the full measurement wrote

Reads the 5 cm mesh with duplicates removed (runs/ch19/vdb/full/meshes/vdb5_dedup.npz), the catalogue (runs/ch19/errmesh/full/errmesh.json),
the control's samples of Chapter 16 and the survey, which only scores and colours. The distance of every mesh vertex to the nearest survey point
is found square by square, so that the survey never lies in memory twice. It is exact up to REACH and is stored as REACH beyond that.

Checks, written before the first run. The known answers are errmesh.json's, which searched one tree over the whole survey:
- P1: in each cell the number of survey points near the path equals the record's exactly
- P2: in each cell a new set of samples, from another seed, has a precision and a recall within 0.01 of the record's
- P3 (full run): the share of the mesh's area within 5 cm, each vertex counted with a third of its triangles, is within 0.01 of 0.8376
- P4: for 50 vertices the distance by brute force over every survey point equals the stored one to 1e-6 m
The smoke run measures cell 2 alone and leaves P3 out.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz
import labs.ch16.surfaces as M
from labs.ch19.draw import arrays, draw

REACH, HALF, WIN, SQUARE = 1.0, 2.5, 8.0, 25.0
BANDS = (0, 1, 3, 6, 10, 15, 40)


def window(sx, sy, lo, hi, pad):
    return np.flatnonzero((sx > lo[0] - pad) & (sx < hi[0] + pad) & (sy > lo[1] - pad) & (sy < hi[1] + pad))


def nearest(P, G):
    if len(G) == 0:
        return np.full(len(P), REACH)
    return np.minimum(cKDTree(G).query(P, distance_upper_bound=REACH, workers=4)[0], REACH)


def near(tree, P):
    return tree.query(P, distance_upper_bound=M.TAU, workers=4)[0] < M.TAU


def bands(h, d, w=2500):
    """By height h above the lowest surface: area (m2), median distance (cm), share beyond 5 cm and beyond 25 cm."""
    out = []
    for a, b in zip(BANDS, BANDS[1:]):
        m = (h >= a) & (h < b)
        if m.sum() > 50:
            out.append(dict(height_m=[a, b], area_m2=round(m.sum() / w, 2), median_cm=round(100 * float(np.median(d[m])), 1),
                            beyond_5cm=round(float((d[m] >= 0.05).mean()), 3), beyond_25cm=round(float((d[m] >= 0.25).mean()), 3)))
    return out


def layer(Y):
    """The horizontal direction in which most of the points Y (n, 2) fall into one layer of 10 cm: count, direction, place of the layer, angle."""
    best = (0,)
    for a in np.radians(np.arange(0, 180)):
        n = np.array([np.cos(a), np.sin(a)]); c, e = np.histogram(Y @ n, np.arange(-9, 9, 0.1))
        if c.max() > best[0]:
            best = (int(c.max()), n, e[c.argmax()] + 0.05, a)
    return best


def lost_depth(z):
    """Where the lost survey points of a cell lie: metres in front of the facade of the picture (negative: behind it) and above the ground, percentiles 5, 25, 50, 75, 95,
    and the share within 30 cm of the facade's face. The facade is the layer that most vertices on the survey, 2 to 12 m up, form in the 16 m around the cell."""
    g = np.percentile(z["X"][:, 2], 1); xy, q, V, L = z["xy"], z["view"], z["V"], z["lost"]; L = L[np.all(np.abs(L[:, :2] - xy) <= HALF, 1)]
    _, n, at, a = layer(V[(V[:, 2] > g + 2) & (V[:, 2] < g + 12) & (z["d"] < M.TAU)][:, :2] - xy); y = ((L[:, :2] - xy) @ n - at) * np.sign((q - xy) @ n - at); p = (5, 25, 50, 75, 95)
    return dict(normal_deg=round(float(np.degrees(a))), in_front_m=np.percentile(y, p).round(1).tolist(), height_m=np.percentile(L[:, 2] - g, p).round(1).tolist(), within_30cm=round(float((np.abs(y) <= 0.3).mean()), 2))


def depth(z):
    """Where the failing samples of a cell lie along the normal of its facade, positive towards the path: share of all failures, median distance (cm).
    The normal is the horizontal direction in which most samples on the survey, above 1.5 m, fall into one layer of 10 cm."""
    X, d, xy, q = z["X"].astype(float), z["dX"], z["xy"], z["view"]; f = d >= M.TAU; h = X[:, 2] - np.percentile(X[:, 2], 1); Y = X[~f & (h > 1.5)][:, :2] - xy; best = layer(Y)
    _, n, at, a = best; y = ((X[:, :2] - xy) @ n - at) * np.sign((q - xy) @ n - at)
    out = dict(normal_deg=round(float(np.degrees(a))), layer_share=round(float(best[0] / len(Y)), 2), ground=round(float((f & (h <= 0.3)).sum() / f.sum()), 2))
    for name, lo, hi in (("behind_over_1m", -9, -1), ("behind_30cm_to_1m", -1, -0.3), ("within_30cm", -0.3, 0.3), ("in_front_over_30cm", 0.3, 9)):
        m = f & (h > 0.3) & (y >= lo) & (y < hi); out[name] = [round(float(m.sum() / f.sum()), 2), round(100 * float(np.median(d[m])), 1) if m.any() else None]
    return out


def verdict(o):
    return [("P1", o["cell"], o["survey_points"][0] == o["survey_points"][1]), ("P2", o["cell"], max(abs(a - b) for a, b in (o["precision"], o["recall"])) < 0.01)]


def measure(runs, smoke):
    runs = Path(runs); out = runs / "ch19/cells" / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True)
    rec = json.loads((runs / "ch19/errmesh/full/errmesh.json").read_text())
    z = np.load(runs / "ch19/vdb/full/meshes/vdb5_dedup.npz"); V, T = z["V"].astype(np.float32), z["T"].astype(np.int32)
    G = read_pcd(S.tls_path("kb04")); sx, sy = np.array(G["x"]), np.array(G["y"])
    box = np.array([[G[a].min() for a in "xyz"], [G[a].max() for a in "xyz"]], float)
    ts, tt = S.tum(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    path = S.interp(ts, tt, np.arange(ts[0], ts[-1], 0.5))[:, :3, 3]; path = path[np.isfinite(path[:, 0])]; tp = cKDTree(path)
    t = np.load(runs / "ch01/tls.npz"); G4 = t["xyz"].astype(np.float64) + t["offset"]
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]).astype(np.float64); area = np.linalg.norm(n, axis=1) / 2
    N = np.stack([np.bincount(T.ravel(), np.repeat(n[:, k], 3), len(V)) for k in range(3)], 1); del n
    N = (N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)).astype(np.float32); mid = V[T].mean(1)[:, :2]
    res = dict(vertices=len(V), outside_box=int((~np.all((V >= box[0]) & (V <= box[1]), 1)).sum()), start=path[0].tolist(), cells=[]); ok = []
    todo = [("precision", c) for c in rec["precision_fail"]] + [("recall", c) for c in rec["recall_fail"]]
    for i, (kind, c) in enumerate(todo, 1):
        if smoke and i != 2:
            continue
        done = out / f"cell-{i}.json"
        if done.exists() and not smoke:                                       # a run that was cut off goes on where it stopped
            o = json.loads(done.read_text()); res["cells"].append(o); ok += verdict(o); continue
        # cells lie on a 5 m lattice: the record's 0.1 m rounding is undone with the origin found from its first cell
        xy = path[0][:2] + np.array(c["xy_from_start_m"]); lat = np.floor(xy / 5) * 5 + 2.5; xy = lat if np.abs(lat - xy).max() < 0.06 else xy
        q = path[0][:2] + np.array(c["view_from_m"]); lo, hi = xy - WIN, xy + WIN
        g = xyz(G[window(sx, sy, lo, hi, REACH)]).astype(np.float64)
        f = T[np.all((mid > lo - 0.5) & (mid < hi + 0.5), 1)]; X = M.sample(V.astype(np.float64), f, np.random.default_rng(i)); X = X[np.all((X >= box[0]) & (X <= box[1]), 1)]
        d = nearest(X, g); P = []
        for p in (runs / "ch16/surfaces/full/samples").glob("*_points.npy"):
            a = np.load(p); P.append(a[np.all((a[:, :2] > lo - 1) & (a[:, :2] < hi + 1), 1)])
        P = np.concatenate(P).astype(np.float64); P = P[np.all((P >= box[0]) & (P <= box[1]), 1)]; tx, tc = cKDTree(X), cKDTree(P)
        lost = lambda A: ~near(tx, A) & near(tc, A)
        inc = lambda A: np.all(np.abs(A[:, :2] - xy) <= HALF, 1)
        gn = g[inc(g)]; gn = gn[tp.query(gn, distance_upper_bound=15, workers=4)[0] < 15]; miss = ~near(tx, gn); ls = lost(gn)
        a, r = inc(X), c["cell"]; ground = float(np.percentile(X[a, 2], 1)); lh = gn[ls, 2] - ground
        near4 = G4[window(G4[:, 0], G4[:, 1], lo, hi, 0)]; l4 = near4[lost(near4)]
        v = np.flatnonzero(np.all((V[:, :2] >= lo) & (V[:, :2] <= hi), 1)); dv = nearest(V[v].astype(np.float64), g); dv[~np.all((V[v] >= box[0]) & (V[v] <= box[1]), 1)] = np.nan
        np.savez(out / f"cell-{i}.npz", V=V[v], N=N[v], d=dv.astype(np.float32), lost=l4.astype(np.float64), xy=xy, view=q, X=X[a].astype(np.float32), dX=d[a].astype(np.float32))
        o = dict(cell=i, kind=kind, survey_points=[len(gn), r["survey_points"]], precision=[float((d[a] < M.TAU).mean()), r["mesh_precision"]],
                 recall=[float(1 - miss.mean()), r["mesh_recall"]], lost=[int(ls.sum()), c["n"] if kind == "recall" else None],
                 median_cm=round(100 * float(np.median(d[a])), 1), beyond_25cm=round(float((d[a] >= .25).mean()), 3),
                 in_cell=bands(X[a, 2] - ground, d[a]), in_picture=bands(X[:, 2] - ground, d),
                 lost_height_m=np.round(np.percentile(lh, [5, 25, 50, 75, 95]), 1).tolist() if len(lh) else None,
                 survey_share_lost_by_height=[dict(height_m=[p, s], points=int(m.sum()), lost=round(float(ls[m].mean()), 3)) for p, s in zip(BANDS, BANDS[1:])
                                              if (m := (gn[:, 2] - ground >= p) & (gn[:, 2] - ground < s)).sum() > 500])
        res["cells"].append(o); print(json.dumps(o), flush=True); done.write_text(json.dumps(o)); ok += verdict(o)
    del G4, t
    for o in res["cells"]:
        if o["kind"] == "precision":
            o["failures_by_depth"] = depth(arrays(out / f"cell-{o['cell']}.npz"))
        else:
            o["lost_by_depth"] = lost_depth(arrays(out / f"cell-{o['cell']}.npz"))
    if smoke:
        w = arrays(out / "cell-2.npz"); Q, dq = w["V"].astype(np.float64), w["d"].astype(float)
    else:
        D = np.full(len(V), REACH, np.float32); k = np.floor(V[:, :2] / SQUARE).astype(np.int32); order = np.lexsort((k[:, 1], k[:, 0])); ks = k[order]
        cut = np.r_[0, np.flatnonzero(np.any(ks[1:] != ks[:-1], axis=1)) + 1, len(V)]
        for s, (a, b) in enumerate(zip(cut, cut[1:])):
            lo = ks[a] * SQUARE; D[order[a:b]] = nearest(V[order[a:b]].astype(np.float64), xyz(G[window(sx, sy, lo, lo + SQUARE, REACH)]).astype(np.float64))
            if s % 10 == 0:
                print("square", s, "of", len(cut) - 1, flush=True)
        D[~np.all((V >= box[0]) & (V <= box[1]), 1)] = np.nan; np.savez(out / "mesh.npz", V=V, N=N, d=D)
        w = np.bincount(T.ravel(), np.repeat(area, 3), len(V)); m = np.isfinite(D); share = float((w[m] * (D[m] < M.TAU)).sum() / w[m].sum())
        res["share_of_area_within_5cm"] = [share, rec["precision"]]; ok.append(("P3", 0, abs(share - rec["precision"]) < 0.01)); Q, dq = V.astype(np.float64), D.astype(float)
    pick = np.random.default_rng(4).choice(np.flatnonzero(np.isfinite(dq)), 50, replace=False); best = np.full(50, np.inf); c0 = Q[pick].mean(0)
    for a in range(0, len(G), 2_000_000):
        g = xyz(G[a:a + 2_000_000]) - c0
        best = np.minimum(best, ((g ** 2).sum(1)[:, None] - 2 * g @ (Q[pick] - c0).T + ((Q[pick] - c0) ** 2).sum(1)).min(0))
    ok.append(("P4", 0, float(np.abs(np.minimum(np.sqrt(np.maximum(best, 0)), REACH) - dq[pick]).max()) < 1e-6)); res["checks"] = [dict(name=a, cell=b, PASS=bool(c)) for a, b, c in ok]
    res["PASS"] = all(c for *_, c in ok); (out / "cells.json").write_text(json.dumps(res, indent=1)); print("PASS" if res["PASS"] else "FAIL", [o for o in ok if not o[2]])


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if "--draw" in sys.argv:
        draw(Path(a[0]) / "ch19/cells/full", Path(a[1]))
    else:
        measure(a[0], "--smoke" in sys.argv)
