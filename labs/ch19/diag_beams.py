"""Chapter 19: how many beams a voxel catches at a slant, and what the minimum weight costs in square metres.

    export VDB_PYTHON=<python with vdbfusion 0.1.6>
    python -m labs.ch19.diag_beams OUT.json [--smoke]
    python -m labs.ch19.diag_beams OUT.json --surveys RUNS_CH01 RUNS_CH16 [--smoke]

First form. The section on the minimum weight counted the beams through one FACE of a voxel, v^2 cos(theta). The fusion updates every
voxel a beam passes through within the band, so the count follows the area of the voxel's SHADOW across the beam,
v^2 (|ux| + |uy| + |uz|) for a unit direction u in voxel axes. Three parts:
 beams   a simulated wall, 100 beams per voxel face held across the beam, fused by recon3d.tsdf.fuse
 mesh    the same wall by the library, with a minimum weight between the two predictions
 wall    the 10 m square and the 100 sweeps of Section 19.3: median weight of the voxels on the wall over both predictions, by slant
 same_count  pieces of wall with the same expected count, split at their median slant: found at a minimum weight of 10, and the median
         of weight over expectation with the voxels nobody hit counted as 0
 prices  the same square: wall missed and false surface at each minimum weight, a survey point counted (a) as 25 cm2, (b) as 25 cm2 over
         |nx| + |ny| + |nz| of its normal, (c) as the area of a disc of 5 cm over the number of survey points in it
Written before the first run:
 S1 at 0, 45 and 60 degrees, grid turned by 0 and 17 degrees, the median count is within 5 % of the shadow's
 S2 at 60 degrees and a minimum weight of 80 the library meshes at least 90 % of the wall (the face formula expects 50 beams, the
    shadow's 137), and at a minimum weight of 180 less than 1 %
 S3 a plane of known area turned by 17 degrees, with 3 mm of roughness and 1 cm between points: (c) gives its area within 5 %
 S4 on the real square the surface that map and survey share has the same area measured on the mesh and by (c), within 10 %
Smoke run, ten sweeps: S1 and S2 pass, S3 and S4 fail, and both stay as they are. Two causes, each with a test and its limit written
before the second run:
 S3b the made-up points stood on a lattice of 1 cm, and a disc of 5 cm has 12 of its 81 lattice points exactly on its rim, which 3 mm of
    roughness puts outside: pi 25 / 69 = 1.138, the ratio found. With the points at random places in their 1 cm squares: within 5 %
 S4b "within 5 cm" also counts the survey up to 5 cm beyond every edge of the mesh, and a mesh of few beams is full of holes. If only
    survey points count that have a sample of the mesh within 1.5 cm measured along the surface, the areas agree within 10 %
Second form (survey_sizes): the recall of the control over the whole walk on the 1 cm survey, which the totals of Chapters 17 and 19 use,
and on the 4 cm survey, which their class tables use, from the same samples. Known answers: 0.9045 and 56.8 million points in
results/ch16, and the four class recalls in results/ch19, whose mean weighted by points is 0.8657.
The survey is used for scoring only.
"""
import argparse, json, os, subprocess, tempfile
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as SP
from recon3d.observations import plane_offset, square_returns, survey_square
from recon3d.pcd import read_pcd, xyz
from recon3d.tsdf import fuse
from recon3d.voxels import pack, unpack

V, ROOT = 0.05, Path(__file__).resolve().parents[2]
LO, SIZE = np.array([-30.0, 5.0]), 10
STEP = np.radians(0.6) * np.radians(1.45)


def library(o, p, least):
    with tempfile.TemporaryDirectory() as d:
        np.savez(f"{d}/rays.npz", O=o, P=p)
        subprocess.run([os.environ["VDB_PYTHON"], "-W", "error", "-m", "labs.ch19.integrate", "--rays", f"{d}/rays.npz", f"{d}/m.npz",
                        str(V), str(least), "0"], check=True, capture_output=True, cwd=ROOT)
        z = np.load(f"{d}/m.npz"); return z["V"], z["T"]


def area(v, f):
    return np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2


def turned(deg):
    t = np.radians(deg); return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])


def slanted_wall(deg, turn, g, half=1.0, per_face=100):
    """Parallel beams, per_face for each v^2 held across them, onto a wall of 2 half squared; rays in the grid's frame."""
    a = np.radians(deg); n = g.poisson(per_face / V**2 * np.cos(a) * (2 * half) ** 2)
    p = np.c_[g.uniform(-half, half, n), np.full(n, 0.013), g.uniform(-half, half, n)]; u = np.array([np.sin(a), np.cos(a), 0.0])
    R = turned(turn); return (p - 10 * u) @ R.T, p @ R.T, R, R @ u


def beams(g):
    rows = []
    for turn in (0, 17):
        for deg in (0, 30, 45, 60, 75):
            o, p, R, u = slanted_wall(deg, turn, g); k, _, W = fuse(o, p, V, kind="line"); c = (unpack(k) + 0.5) * V @ R
            m = (abs(c[:, 0]) < 0.5) & (abs(c[:, 2]) < 0.5) & (abs(c[:, 1] - 0.013) < V / 2)
            rows.append(dict(slant=deg, turn=turn, median=float(np.median(W[m])), face=100 * float(np.cos(np.radians(deg))),
                             shadow=100 * float(abs(u).sum())))
    return rows


def library_mesh(g):
    o, p, R, _ = slanted_wall(60, 0, g); out = {}
    for least in (0, 80, 180):
        v, f = library(o, p, least); c = v[f].mean(1) if len(f) else np.zeros((0, 3))
        m = (abs(c[:, 0]) < 0.5) & (abs(c[:, 2]) < 0.5); out[str(least)] = float(area(v, f)[m].sum())
    return out


def disc_area(points, tree, r=V):
    """Square metres each point stands for: a disc of radius r over the number of survey points within r of it."""
    return np.pi * r**2 / tree.query_ball_point(points, r, return_length=True, workers=4)


def plane_known(g, jitter):
    x, z = (a.ravel() for a in np.meshgrid(np.arange(0, 3, 0.01), np.arange(0, 3, 0.01)))
    if jitter:
        x, z = x + g.uniform(0, 0.01, len(x)), z + g.uniform(0, 0.01, len(z))
    q = np.c_[x, 2.013 + g.normal(0, 0.003, len(x)), z] @ turned(17).T; t = cKDTree(q)
    first = np.unique(np.floor(q / V).astype(int), axis=0, return_index=True)[1]
    inner = (abs(x - 1.5) < 1) & (abs(z - 1.5) < 1)                       # the discs of the rim are cut off
    return dict(true=9.0, cells=len(first) * V**2, normals=len(first) * V**2 / abs(turned(17) @ [0, 1, 0]).sum(),
                discs_inner=float(disc_area(q[inner], t).sum()), true_inner=float(inner.sum() * 1e-4))


def real(sweeps, g):
    o, p, s = square_returns("kb04", sweeps, LO, SIZE)
    dense = survey_square("kb04", LO, SIZE); tree = cKDTree(dense)
    sv = dense[np.all((dense[:, :2] > LO) & (dense[:, :2] < LO + SIZE), 1) & (dense[:, 2] < o[:, 2].max() + 12)]
    wall = sv[np.unique(np.floor(sv / V).astype(int), axis=0, return_index=True)[1]]
    places = np.array([o[s == i].mean(0) for i in np.unique(s)]); normal = plane_offset(wall, dense, tree, np.tile(places.mean(0), (len(wall), 1)))[1]
    # by slant
    pick = np.sort(g.choice(len(wall), 20_000, replace=False)); q, nq = wall[pick], normal[pick]; face, shadow, held = np.zeros((3, len(q)))
    for c in places:
        t = c - q; r = np.linalg.norm(t, axis=1); u = t / r[:, None]; k = np.where(r > 1, V**2 / (r**2 * STEP), 0)
        face += k * abs((nq * u).sum(1)); shadow += k * abs(u).sum(1); held += k
    key, _, W = fuse(o, p, V, kind="line"); kq = pack(np.floor(q / V).astype(np.int64)); i = np.minimum(np.searchsorted(key, kq), len(key) - 1)
    w = np.where(key[i] == kq, W[i], 0); slant = np.degrees(np.arccos(np.clip(face / held, 0, 1))); rows = []
    for a, b in ((0, 30), (30, 45), (45, 60), (60, 75), (75, 90)):
        m = (slant >= a) & (slant < b) & (w > 0) & (face > 0.05 * len(sweeps))
        if m.any(): rows.append(dict(slant=[a, b], n=int(m.sum()), over_face=float(np.median(w[m] / face[m])), over_shadow=float(np.median(w[m] / shadow[m]))))
    # prices
    one = np.full(len(wall), V**2); with_n = np.where(np.isfinite(normal[:, 0]), V**2 / np.abs(normal).sum(1), V**2)
    even = sv[g.choice(len(sv), min(200_000, len(sv)), replace=False)]; disc = disc_area(even, tree) * len(sv) / len(even)
    table, same = [], []; even_n = plane_offset(even, dense, tree, np.tile(places.mean(0), (len(even), 1)))[1]
    for least in (0, 1, 2, 5, 10, 20, 50):
        v, f = library(o, p, least); A = area(v, f)
        if not len(f):                                                        # ten sweeps never reach a weight of 50
            break
        t = g.choice(len(f), int(2500 * A.sum()), p=A / A.sum()); x, y = g.random((2, len(t), 1))
        x, y = np.where(x + y > 1, 1 - x, x), np.where(x + y > 1, 1 - y, y); X = v[f[t, 0]] + x * (v[f[t, 1]] - v[f[t, 0]]) + y * (v[f[t, 2]] - v[f[t, 0]])
        X = X[np.all((X[:, :2] > LO) & (X[:, :2] < LO + SIZE), 1)]; false = tree.query(X, workers=4)[0] >= 0.05; T = cKDTree(X)
        mw, me = T.query(wall, workers=4)[0] >= 0.05, T.query(even, workers=4)[0] >= 0.05
        table.append(dict(least=least, false=float(false.sum() / 2500), true=float((~false).sum() / 2500), missed_cells=float(one[mw].sum()),
                          missed_normals=float(with_n[mw].sum()), missed_discs=float(disc[me].sum()), found_cells=float(one[~mw].sum()),
                          found_normals=float(with_n[~mw].sum()), found_discs=float(disc[~me].sum())))
        if least == 10:                                                       # equal expected count: the less and the more slanted half
            for a, b in ((0, 10), (10, 20), (20, 40), (40, 1e9)):
                m = (shadow >= a) & (shadow < b) & np.isfinite(face)
                if m.any():
                    cut = np.median(slant[m]); half = [("less", m & (slant <= cut)), ("more", m & (slant > cut))]
                    same.append(dict(beams=[a, b], slant_median=float(cut), **{f"found_{k}": float(1 - mw[pick][h].mean()) for k, h in half},
                                     **{f"count_{k}": float(np.median(w[h] / shadow[h])) for k, h in half}))
        if least == 1:                                                        # S4b
            t = g.choice(len(f), int(10_000 * A.sum()), p=A / A.sum()); x, y = g.random((2, len(t), 1))
            x, y = np.where(x + y > 1, 1 - x, x), np.where(x + y > 1, 1 - y, y); Y = v[f[t, 0]] + x * (v[f[t, 1]] - v[f[t, 0]]) + y * (v[f[t, 2]] - v[f[t, 0]])
            on = np.isfinite(even_n[:, 0]); d, i = cKDTree(Y).query(even[on], k=60, distance_upper_bound=0.05, workers=4)
            to = np.r_[Y, [[1e3, 1e3, 1e3]]][i] - even[on][:, None]; side = to - np.einsum("nki,ni->nk", to, even_n[on])[..., None] * even_n[on][:, None]
            beside = float(disc[on][(np.isfinite(d) & (np.linalg.norm(side, axis=2) < 0.015)).any(1)].sum())
    price = [dict(step=[a["least"], b["least"]], **{k: (b[f"missed_{k}"] - a[f"missed_{k}"]) / (a["false"] - b["false"]) for k in ("cells", "normals", "discs")})
             for a, b in zip(table[1:], table[2:])]
    return dict(returns=len(p), by_slant=rows, table=table, price=price, same_count=same, found_discs_beside=beside)


def survey_sizes(ch01, ch16, smoke):
    """Recall of the 5 cm voxel means on both surveys, square by square (25 m), as labs.ch16.surfaces and labs.ch19.vdb count it."""
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); path = SP.interp(ts, T, np.arange(ts[0], ts[-1], 0.5))[:, :3, 3]
    path = cKDTree(path[np.isfinite(path[:, 0])]); files = sorted(Path(ch16).glob("*_points.npy")); res = {}
    at = {tuple(int(x) for x in f.stem.split("_")[:2]): f for f in files}
    def near(P):
        kept = []
        for i in range(0, len(P), 5_000_000):                                 # in parts: 4 GB must do
            a = P[i:i + 5_000_000]; a = xyz(a).astype(np.float32) if a.dtype.names else a.astype(np.float64)
            kept.append(a[path.query(a.astype(np.float64), distance_upper_bound=15, workers=4)[0] < 15])
        return np.concatenate(kept)
    def coarse():
        z = np.load(Path(ch01) / "tls.npz"); return z["xyz"].astype(np.float64) + z["offset"]
    for name, load in (("survey_4cm", coarse), ("survey_1cm", lambda: read_pcd(SP.tls_path("kb04")))):
        G = near(load()); i, j = np.floor(G[:, :2].T / 25).astype(np.int32); k = i * 10_000 + j + 5000; del i, j
        order = np.argsort(k, kind="stable"); u, start = np.unique(k[order], return_index=True); del k; cut = np.r_[start, len(order)]; hit = n = 0
        for j, (a, b) in enumerate(zip(u // 10_000, u % 10_000 - 5000)):
            if smoke and j not in (len(u) // 2, len(u) // 2 + 1):
                continue
            q = G[order[cut[j]:cut[j + 1]]].astype(np.float64); n += len(q); lo = np.array([a, b]) * 25 - 0.05; Y = []
            for f in (at.get((a + i, b + l)) for i in (-1, 0, 1) for l in (-1, 0, 1)):
                if f is not None:
                    X = np.load(f); Y.append(X[np.all((X[:, :2] >= lo) & (X[:, :2] < lo + 25.1), 1)])
            Y = np.concatenate(Y) if Y else np.zeros((0, 3))
            if len(Y):
                hit += int((cKDTree(Y.astype(np.float64)).query(q, distance_upper_bound=0.05, workers=4)[0] < 0.05).sum())
        res[name] = dict(points=n, recall=hit / n); del G
    return res


def main():
    a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("--surveys", nargs=2); a.add_argument("--smoke", action="store_true"); a = a.parse_args()
    g = np.random.default_rng(19); res = dict(smoke=a.smoke)
    if a.surveys:
        res.update(survey_sizes(*a.surveys, a.smoke))
    else:
        res["beams"] = beams(g); res["library_mesh_m2"] = m = library_mesh(g); res["plane"] = q = plane_known(g, False); res["plane_jittered"] = j = plane_known(g, True)
        res["wall"] = w = real(np.linspace(4100, 4498, 10 if a.smoke else 100).astype(int), g); t = w["table"][1]
        res["checks"] = dict(S1=bool(all(abs(r["median"] / r["shadow"] - 1) < 0.05 for r in res["beams"] if r["slant"] in (0, 45, 60))),
                             S2=bool(m["80"] > 0.9 * m["0"] and m["180"] < 0.01 * m["0"]), S3=bool(abs(q["discs_inner"] / q["true_inner"] - 1) < 0.05),
                             S4=bool(abs(t["found_discs"] / t["true"] - 1) < 0.10),
                             S3b=bool(abs(j["discs_inner"] / j["true_inner"] - 1) < 0.05), S4b=bool(abs(w["found_discs_beside"] / t["true"] - 1) < 0.10))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
