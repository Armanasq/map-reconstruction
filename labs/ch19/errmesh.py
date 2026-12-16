"""Chapter 19, lab: the error-coloured mesh and the catalogue of failures (19.5).

    python -W error -m labs.ch19.errmesh RUNS_DIR ASSETS_DIR [--smoke]

Reads the mesh of VDBFusion at 5 cm with duplicates removed (runs/ch19/vdb/{smoke,full}/meshes/vdb5_dedup.npz) and
redraws its samples exactly as labs.ch19.vdb did (Chapter 16's sample() with the generator seeded 1900, the meshes
sampled in the same order), so that the failures catalogued here are the ones that were scored. The control, the
5 cm voxel means, is rebuilt as labs.ch19.vdb built it. A sample is a precision failure if no survey point lies
within 5 cm of it. A survey point within 15 m of the path is lost by the fusion if a control sample lies within 5 cm
of it and no mesh sample does. Both are counted in 5 m cells, and the cells with the most failures of each kind, at
least 20 m apart, are the catalogue. For each, the precision and recall of the mesh and of the control in the cell
and the class of the lost survey points (Chapter 5's labels on Chapter 1's 4 cm survey) are reported, and an image
is drawn from the nearest point of the path. The cells with the most survey points the mesh misses, whether or not
the control recalls them, are listed too, without images (recall_fail_raw).
History: the first full run ranked recall failures by every missed survey point. Its cells were roofs and a tree
canopy that the control misses as well, places the sensor did not see, so the ranking was changed to points lost by
the fusion. The first ranking is kept as recall_fail_raw.
E3 failed on its first smoke and full run, in the seventh decimal: labs.ch19.vdb stores the control's samples as
float32 before scoring, and this module kept them as float64. Rounded to float32 the same way, the smoke run matches
in every digit.

Checks, written before the first run:
- E1, reproduction: the precision and recall recomputed from the redrawn samples equal vdb.json's to 1e-12
- E3, reproduction (added with the control): the control's precision and recall equal vdb.json's to 1e-12
- E2, a second method: for 50 random samples the distance to the nearest survey point by brute force (numpy over
  every survey point) equals the k-d tree's to 1e-9 m

Writes RUNS_DIR/ch19/errmesh/{smoke,full}/errmesh.json and ASSETS_DIR/errmesh{,-dark}.webp, ASSETS_DIR/fail-N.webp.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord
import labs.ch15.accumulate as A
import labs.ch16.surfaces as M
import labs.ch18.fusion as F18
import labs.ch19.render as R
from labs.ch19.vdb import SETTINGS
from labs.ch01.chart import THEMES, themed
from matplotlib.colors import to_rgb

CELL, SEP, TOP = 5.0, 20.0, 4
CLASSES = {0: "unlabelled", 1: "planar", 2: "edge", 3: "thin", 4: "vegetated"}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def redraw(mesh_dir, name):
    """The samples of `name` as labs.ch19.vdb drew them: one generator, meshes in SETTINGS order, squares in np.unique order."""
    rng = np.random.default_rng(1900)
    for n, *_ in SETTINGS:
        z = np.load(mesh_dir / f"{n}.npz"); Vt, Ft = z["V"], z["T"].astype(np.int64)
        tk = np.floor(Vt[Ft].mean(1)[:, :2] / M.TILE).astype(np.int64)
        u, inv = np.unique(tk, axis=0, return_inverse=True); inv = inv.ravel()
        order = np.argsort(inv, kind="stable"); cut = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(u)))]
        X = [M.sample(Vt, Ft[order[cut[j]:cut[j + 1]]], rng).astype(np.float32) for j in range(len(u))]
        if n == name:
            return Vt, Ft, np.concatenate(X).astype(np.float64)


def pick(counts, keys):
    """Cells by count, greedily, at least SEP apart."""
    out = []
    for i in np.argsort(-counts, kind="stable"):
        c = (keys[i] + 0.5) * CELL
        if counts[i] > 0 and all(np.hypot(*(c - p["xy"])) >= SEP for p in out):
            out.append(dict(xy=c, n=int(counts[i])))
        if len(out) == TOP:
            break
    return out


def main(runs, assets, smoke):
    tag = "smoke" if smoke else "full"; out = Path(runs) / "ch19/errmesh" / tag; out.mkdir(parents=True, exist_ok=True)
    assets = Path(assets); assets.mkdir(parents=True, exist_ok=True)
    src = Path(runs) / "ch19/vdb" / tag; vall = json.loads((src / "vdb.json").read_text())["scores"]; vj, vc = vall["vdb5_dedup"], vall["points"]
    A.init(); TS, TT = A.TS, A.TT
    with RunRecord(out, dict(smoke=smoke, cell_m=CELL, sep_m=SEP, top=TOP, cap_m=R.CAP),
                   [S.tls_path("kb04"), src / "meshes/vdb5_dedup.npz", Path(runs) / "ch01/tls.npz", Path(runs) / "ch05/classify/full/labels.npz"]) as rec:
        V, T, X = redraw(src / "meshes", "vdb5_dedup"); log("samples", len(X))
        G = xyz(read_pcd(S.tls_path("kb04"))).astype(np.float64); gmin, gmax = G.min(0), G.max(0); tg = cKDTree(G)
        path = S.interp(TS, TT, np.arange(TS[0], TS[-1], 0.5))[:, :3, 3]; path = path[np.isfinite(path[:, 0])]; tp = cKDTree(path)
        Gn = G[tp.query(G, distance_upper_bound=15, workers=-1)[0] < 15]
        cov = np.nonzero(np.isfinite(S.interp(TS, TT, A.SW.t)[:, 0, 0]) & np.isfinite(S.interp(TS, TT, A.SW.t + 0.11)[:, 0, 0]))[0]
        if smoke:
            cov = cov[len(cov) // 2: len(cov) // 2 + 60]
        M.init(out); F18.bucket_all(out, cov, set(cov.tolist()))
        Xc = np.concatenate([M.reduce_tile((t, M.V5))["p"].astype(np.float32) for t in sorted((out / "tiles").iterdir())]).astype(np.float64)  # stored as float32 by labs.ch19.vdb
        import shutil; shutil.rmtree(out / "tiles"); Xc = Xc[np.all((Xc >= gmin) & (Xc <= gmax), 1)]
        hpc = tg.query(Xc, distance_upper_bound=M.TAU, workers=-1)[0] < M.TAU; tc = cKDTree(Xc)
        hrc = tc.query(Gn, distance_upper_bound=M.TAU, workers=-1)[0] < M.TAU
        X = X[np.all((X >= gmin) & (X <= gmax), 1)]; dX = tg.query(X, workers=-1)[0]; hp = dX < M.TAU
        rng = np.random.default_rng(19); idx = rng.choice(len(X), 50, replace=False)
        brute = np.array([np.sqrt(((G - X[i]) ** 2).sum(1)).min() for i in idx]); del G
        ts = cKDTree(X); hr = ts.query(Gn, distance_upper_bound=M.TAU, workers=-1)[0] < M.TAU
        res = dict(samples=int(len(X)), precision=float(hp.mean()), recall=float(hr.mean()), survey_near_path=int(len(Gn)))
        res["E1"] = dict(expected=[vj["precision"], vj["recall"]],
                         PASS=bool(abs(res["precision"] - vj["precision"]) < 1e-12 and abs(res["recall"] - vj["recall"]) < 1e-12))
        res["E3"] = dict(expected=[vc["precision"], vc["recall"]], got=[float(hpc.mean()), float(hrc.mean())],
                         PASS=bool(abs(hpc.mean() - vc["precision"]) < 1e-12 and abs(hrc.mean() - vc["recall"]) < 1e-12))
        res["E2"] = dict(max_diff_m=float(np.abs(brute - dX[idx]).max()), PASS=bool(np.abs(brute - dX[idx]).max() < 1e-9)); log(res)
        # cells
        org = np.floor(np.r_[X[:, :2], Gn[:, :2]].min(0) / CELL) * CELL
        def cells(P, bad):
            k = np.floor((P[bad, :2] - org) / CELL).astype(np.int64); u, c = np.unique(k, axis=0, return_counts=True)
            return u, c
        uP, cP = cells(X, ~hp); uR, cR = cells(Gn, ~hr & hrc); uQ, cQ = cells(Gn, ~hr)
        res["precision_fail"] = pick(cP, uP); res["recall_fail"] = pick(cR, uR); res["recall_fail_raw"] = pick(cQ, uQ)
        t = np.load(Path(runs) / "ch01/tls.npz"); G4 = t["xyz"].astype(np.float64) + t["offset"]
        Lb = np.load(Path(runs) / "ch05/classify/full/labels.npz"); Lb = Lb[Lb.files[0]]
        miss4 = (ts.query(G4, distance_upper_bound=M.TAU, workers=-1)[0] >= M.TAU) & (tc.query(G4, distance_upper_bound=M.TAU, workers=-1)[0] < M.TAU)
        dV = tg.query(V, workers=-1)[0]; dV[~np.all((V >= gmin) & (V <= gmax), 1)] = np.nan; del tg
        Nv = vertex_normals(V, T); start = path[0]
        def inside(P, c):
            return np.all(np.abs(P[:, :2] - c) <= CELL / 2, 1)
        for kind in ("precision_fail", "recall_fail", "recall_fail_raw"):
            for p in res[kind]:
                c = p["xy"] + org; p["xy_from_start_m"] = [round(float(v), 1) for v in c - start[:2]]
                a, b, g = inside(X, c), inside(Xc, c), inside(Gn, c)
                p["cell"] = dict(mesh_precision=float(hp[a].mean()) if a.any() else None, control_precision=float(hpc[b].mean()) if b.any() else None,
                                 mesh_recall=float(hr[g].mean()) if g.any() else None, control_recall=float(hrc[g].mean()) if g.any() else None,
                                 survey_points=int(g.sum()), mesh_samples=int(a.sum()), control_samples=int(b.sum()))
                inc = np.all(np.abs(G4[:, :2] - c) <= CELL / 2, 1) & miss4
                lab = np.bincount(Lb[inc], minlength=5) if inc.any() else np.zeros(5, int)
                p["lost_4cm_by_class"] = {CLASSES[i]: int(n) for i, n in enumerate(lab) if n}
                q = path[np.argmin(np.hypot(*(path[:, :2] - c).T))]
                p["view_from_m"] = [round(float(v), 1) for v in q[:2] - start[:2]]
                p.pop("xy")
        figs = images(V, Nv, dV, G4, miss4, path, res, org, assets, smoke); res["images"] = figs
        res["PASS"] = bool(res["E1"]["PASS"] and res["E2"]["PASS"] and res["E3"]["PASS"]); rec.extra["PASS"] = res["PASS"]
        (out / "errmesh.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def vertex_normals(V, T):
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    N = np.stack([np.bincount(T.ravel(), np.repeat(n[:, k], 3), len(V)) for k in range(3)], 1)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def images(V, N, dV, G4, miss4, path, res, org, assets, smoke):
    """The whole mesh from the south-west, light and dark, and one close view per catalogued cell."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable; from matplotlib.colors import Normalize
    names = []; Rw = R.frame(45, 35); C = R.colours(dV, N, Rw); box = R.bounds(V, Rw)
    px = (box[1] - box[0]) / 1800
    for T_, dst, rc in themed(assets / "errmesh.webp"):
        bg = tuple(int(T_["bg"].lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
        img = R.raster(V, C, Rw, box, px, bg)
        with plt.rc_context(rc):
            fig = plt.figure(figsize=(12, 12 * img.shape[0] / img.shape[1] + 0.6), dpi=150)
            ax = fig.add_axes([0, 0.06, 1, 0.94]); ax.imshow(img, interpolation="nearest"); ax.axis("off")
            cax = fig.add_axes([0.3, 0.03, 0.4, 0.015])
            cb = fig.colorbar(ScalarMappable(Normalize(0, R.CAP * 100), R.CMAP), cax=cax, orientation="horizontal")
            cb.set_label("distance to the survey (cm); grey: outside the survey's box"); cb.ax.axvline(5, color=T_["ink2"], lw=1)
            fig.savefig(dst, format="webp", pil_kwargs=dict(quality=82)); plt.close(fig)
        names.append(dst.name)
    i = 0
    for kind in ("precision_fail", "recall_fail"):
        for p in res[kind]:
            i += 1; s = np.asarray(path[0][:2]); c = s + p["xy_from_start_m"]; q = s + p["view_from_m"]
            az = float(np.degrees(np.arctan2(*(c - q)[::-1]))) if np.hypot(*(c - q)) > 1 else 45.0
            Rk = R.frame(az, 30); near = np.all(np.abs(V[:, :2] - c) <= 8, 1)
            mk = np.all(np.abs(G4[:, :2] - c) <= 8, 1) & miss4 & (kind == "recall_fail")
            P = np.r_[V[near], G4[mk]]; Ck = np.r_[R.colours(dV[near], N[near], Rk), np.tile([to_rgb(THEMES["light"]["s2"])], (mk.sum(), 1))]
            if len(P) == 0:
                continue
            img = R.raster(P, Ck, Rk, R.bounds(P, Rk, 0.5), 0.02, (250, 250, 250))
            f = assets / f"fail-{i}.webp"; Image.fromarray(img).save(f, quality=82); p["image"] = f.name; names.append(f.name)
    return names


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], a[1], "--smoke" in sys.argv)
