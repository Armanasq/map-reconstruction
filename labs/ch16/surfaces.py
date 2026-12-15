"""Chapter 16 lab: three surfaces from the accumulated map of Keble College 04, scored against the survey with the points
they were built from as the control.

    python -m labs.ch16.surfaces OUT_DIR [--smoke]

Input (16.1): every covered sweep, returns 1-60 m, identical dual-return copies removed, each return placed with the pose
at its own time (Chapters 14, 15). Returns are reduced to 5 cm voxels holding the mean position, the mean sensor origin
of their returns and the return count. 5 cm is the evaluation threshold, and it keeps the largest tile within what the
three methods can triangulate in memory. The 5 cm points are the control.
Methods, each on 25 m ground tiles with a 2 m margin, keeping triangles whose centroid lies in the tile's core. Every
setting is fixed here, from the voxel size, before any scored run:
  poisson      screened Poisson (Open3D), normals from 20 neighbours turned towards their voxel's mean origin, depth 10
               (cells of about 3 cm on a 29 m tile, scale 1.1), untrimmed
  poisson_trim the same mesh without the triangles that have a vertex more than 10 cm (two voxels) from every input point
  bpa          ball pivoting (Open3D), same normals, ball radii 5, 10 and 20 cm (one, two and four voxels)
  visibility   Delaunay tetrahedra of the points, labelled inside or outside by a minimum s-t cut (after Labatut et al.,
               2009). Each point's ray from its mean origin, weighted by its voxel's return count, is sampled every fifth of the point spacing (1 cm) over the last 1 m before the
               point, finer than the tetrahedra, so that a ray counts every tetrahedron it crosses (Jancosek and Pajdla,
               2014, Eq. 1):
               every tetrahedron it crosses gets one unit of capacity to the source (outside), the tetrahedron 5 cm behind
               the point one unit to the sink (inside), and every facet the ray crosses between neighbouring samples one
               unit against being cut. Every facet also costs 1 to cut (smoothness). Points on an enlarged box (1 m
               out, 1 m apart) are added so that space behind a wall has tetrahedra too; facets touching them are
               dropped. The surface is the facets between inside and outside
Scoring (16.4): each mesh is sampled uniformly at one point per 4 cm^2 (seeded). Precision at 5 cm of the samples against
the whole survey, recall at 5 cm of the survey within 15 m of the path against the samples, as in Chapter 15. Each
method is compared with the control by the paired block bootstrap of Chapter 13 (10 m squares). A difference is called
one only if it exceeds 1.96 of its own standard errors. The minimum detectable effect is restated from those errors.
The survey is read only for scoring.

Checks, written before running:
 R1 (reproduction, smoke) the builder with 1 cm voxels on the smoke sweeps gives Chapter 15's smoke map: 1,484,030
    returns in 1,426,946 voxels (results of labs/ch15/accumulate.py --smoke)
 A1 (accounting, full) the returns read, written to tiles and counted in the 5 cm voxels all equal 202,706,152, Chapter
    15's full count
 M1 (known answer) a sphere of radius 1 m sampled with 20,000 points and 2 mm noise, each seen from an origin on its
    own radius 2 m outside the sphere: the trimmed Poisson mesh has 99 % of its samples within 5 mm of the sphere and covers 99 % of
    a 10,000-point reference sampling of it within 5 mm
 M2 (known answer) the same sphere, ball pivoting with radii 5, 10, 20 cm: 99 % of samples within 5 mm, coverage 95 %
 M3 (known answer) a 4 x 4 x 3 m room sampled every 2 cm with 2 mm noise, seen from three positions inside it, plus a
    cluster of 300 points 0.5 m in front of one wall, seen from the first position in one sweep, while the wall
    behind it is seen through it from there in ten (as later sweeps see through a person who has walked on): the
    visibility mesh has 99 % of its samples within 1 cm of the walls, covers 95 % of them within 2 cm, and
    has no sample within 10 cm of the cluster's centre
History. Before the first smoke run, M1-M3 were run alone and failed. M1 and M2 measured coverage with mesh samples
2 cm apart against a 5 mm tolerance, so a covered surface scored 0.18; the checks now sample their meshes every 1 mm
(the criterion is unchanged). M3 found the visibility method had no tetrahedra behind the room's walls, so nothing could
be labelled inside: the Delaunay hull was the room itself. The auxiliary box points were added, and the source link
that tetrahedra on the hull had was removed, since the hull is now the auxiliary box. M3 then still meshed the cluster:
only 60 of the wall rays pass through it, against its 300 points, so the scene did not have the property the check
describes. In a voxel map each voxel casts one ray however many sweeps saw it, which is the same defect on real data.
Rays are now weighted by their voxel's return count, and M3's wall behind the cluster carries ten returns per point. M3
still failed: walls within 1 cm 99.98 %, coverage 100 %, but a sample 3.6 cm from the cluster's centre. Cause test
(tetrahedra within 8 cm of the cluster, labels and links read from the graph): the 13 left inside all have sink links and
no source link, and 1,280 of the 1,787 around them are crossed by no ray. Rays about 1.7 cm apart miss tetrahedra this
small, so islands with only "inside" evidence survive. M3 stays failed. The smoothness weight was not changed to make
it pass. M3 was reopened after a literature search: Jancosek and Pajdla (2014, Eq. 1) count every tetrahedron a line of
sight intersects, and the 2.5 cm samples skipped tetrahedra smaller than the step, which is exactly the islands the
cause test found. Sampling at a fifth of the point spacing (4 mm for M3's 2 cm grid) passed M3 unchanged: walls 100 %
within 1 cm, coverage 100 %, nearest sample 0.50 m from the cluster's centre. The lab samples at 1 cm on its 5 cm map.
The first full run was stopped by the machine running out of memory. Measured on the largest tile (2.8 M points), the
visibility method peaks at 12.2 GB, 7.4 GB of it in the Delaunay triangulation, so tiles are now scheduled against a memory
budget (16 GB of estimates still exceeded a 20 GB cap at tile 34 of 52, as the estimates leave out the parent
process and page cache; 11 GB was used), and each worker reads its tile from disk and writes its samples back. A rewrite that summed facet crossings per
chunk first gave a different mesh: tetrahedron indices are 32-bit and the facet key overflowed. With 64-bit keys the
mesh is identical to the original code's on a 411,266-point strip of a real tile. Open3D's Poisson prints "bad average
roots: N" on some tiles: PoissonRecon clamps an iso-vertex whose interpolated root falls outside its octree edge to the
edge's end, so each of the N vertices moves by at most one finest edge (about 3 cm at depth 10). N was 1 to 11 per tile
in the killed run, among millions of vertices.
The first scoring pass built one k-d tree over all mesh samples (about 490 million on the full run) and was stopped
at the 20 GB cap. Scoring now goes square by square (score()), and the bootstrap runs on per-block sums with the draws of
labs.ch13.floor.boot; on the smoke run every score, standard error included, is identical to the first version's.
The control's precision was 0.553 on the full run against 0.814 on the smoke run; labs/ch16/diag_points.py tested the
cause (voxels counted once: weighted by returns the precision stays at 0.83-0.84 for any number of sweeps).
SMOKE (--smoke): the 60 sweeps of Chapter 15's smoke run, 200 resamples. --score-only rescores the samples of an earlier
run of this code from its stage.json. Writes surfaces.json.
"""
import json, shutil, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow
from scipy.spatial import Delaunay, cKDTree
from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord
from labs.ch13.floor import blocks
from labs.ch14.deskew import world
import labs.ch15.accumulate as A

TILE, MARGIN, V5, TAU, SPACING = 25.0, 2.0, 0.05, 0.05, 0.02
WORKERS, BUDGET_GB = 4, 11.0                                            # meshing processes, and the memory they may share
GB_PER_MPOINT, GB_BASE = 4.4, 0.5      # measured: 12.2 GB peak for the largest tile (2.8 M points), Delaunay and flow
DEPTH, TRIM, RADII = 10, 0.10, (0.05, 0.10, 0.20)
TRUNC, BEHIND, SMOOTH = 1.0, 0.05, 1
STEP_PER_SPACING = 0.2                                                  # ray samples per point spacing
AUX_PAD, AUX_STEP = 1.0, 1.0
METHODS = ("points", "poisson", "poisson_trim", "bpa", "visibility")
OUT = None


def log(*a):
    import time; print(time.strftime('%H:%M:%S'), *a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- input map
def bucket(job):
    """Place the returns of some sweeps, with their sensor origins, and append them to 25 m tiles on disk."""
    cid, idx, covered = job; kept = 0; parts = {}
    for i in idx:
        if i not in covered:
            continue
        a = A.SW[i]; a = a[~S.dual_duplicate_mask(a)]; p = xyz(a).astype(np.float64); r = np.linalg.norm(p, axis=1)
        k = np.isfinite(r) & (r >= 1) & (r <= 60); t = a["timestamp"][k].astype(np.float64)
        w = world(p[k], t, A.TS, A.TT, "point"); o = (S.interp(A.TS, A.TT, t) @ S.T_BASE_LIDAR)[:, :3, 3]
        ok = np.isfinite(w[:, 0]); w, o = w[ok], o[ok]; kept += len(w)
        tk = np.floor(w[:, :2] / TILE).astype(np.int64)
        for key in np.unique(tk, axis=0):
            m = np.all(tk == key, 1); parts.setdefault(tuple(key), []).append(np.c_[w[m], o[m]].astype(np.float32))
    for key, v in parts.items():
        d = OUT / "tiles" / f"{key[0]}_{key[1]}"; d.mkdir(parents=True, exist_ok=True); np.save(d / f"{cid}.npy", np.concatenate(v))
    return kept


def reduce_tile(args):
    """Voxel means of position and origin, and return counts, for one tile at voxel size v."""
    tile, v = args
    X = np.concatenate([np.load(f) for f in sorted(tile.glob("*.npy"))]).astype(np.float64)
    key, inv, cnt = np.unique(A.pack(np.floor(X[:, :3] / v).astype(np.int64)), return_inverse=True, return_counts=True)
    m = np.stack([np.bincount(inv, X[:, j]) for j in range(6)], 1) / cnt[:, None]
    return dict(p=m[:, :3], o=m[:, 3:], n=cnt, returns=len(X))


def build(out, idx, covered, v):
    global OUT
    OUT = out; shutil.rmtree(out / "tiles", ignore_errors=True)
    jobs = [(k, c.tolist(), covered) for k, c in enumerate(np.array_split(idx, max(len(idx) // 40, 1)))]
    with Pool(16, initializer=init, initargs=(out,)) as pool:
        kept = sum(pool.map(bucket, jobs, chunksize=1))
    with Pool(6) as pool:
        R = pool.map(reduce_tile, [(t, v) for t in sorted((out / "tiles").iterdir())], chunksize=1)
    shutil.rmtree(out / "tiles")
    return kept, R


def init(out=None):
    global OUT
    A.init()
    if out is not None:
        OUT = Path(out)


# ---------------------------------------------------------------- methods
def normals(P, O):
    import open3d as o3d
    pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(P)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(20)); N = np.asarray(pc.normals).copy()
    N[np.einsum("ij,ij->i", N, O - P) < 0] *= -1; pc.normals = o3d.utility.Vector3dVector(N); return pc


def poisson(P, O):
    import open3d as o3d
    m, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(normals(P, O), depth=DEPTH, scale=1.1, linear_fit=False, n_threads=1)
    return np.asarray(m.vertices), np.asarray(m.triangles)


def trim(V, F, P):
    far = cKDTree(P).query(V)[0] > TRIM; return V, F[~far[F].any(1)]


def bpa(P, O):
    import open3d as o3d
    m = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(normals(P, O), o3d.utility.DoubleVector(list(RADII)))
    return np.asarray(m.vertices), np.asarray(m.triangles)


def _sum_by_key(k, w):
    u, inv = np.unique(k, return_inverse=True); return u, np.bincount(inv, w, len(u)).astype(np.int64)


def visibility(P, O, n=None, spacing=V5):
    """Delaunay tetrahedra labelled by a minimum s-t cut over ray evidence (see the module docstring)."""
    n0 = len(P); lo, hi = P.min(0) - AUX_PAD, P.max(0) + AUX_PAD                  # auxiliary points on an enlarged box
    g = [np.linspace(lo[k], hi[k], max(int(np.ceil((hi[k] - lo[k]) / AUX_STEP)), 1) + 1) for k in range(3)]
    B = np.array(np.meshgrid(*g, indexing="ij")).reshape(3, -1).T
    B = B[np.any(np.isclose(B, lo) | np.isclose(B, hi), 1)]; P = np.r_[P, B]
    D = Delaunay(P); T, Nb = D.simplices, D.neighbors; m = len(T); src = np.zeros(m, np.int64); snk = np.zeros(m, np.int64)
    w8 = np.ones(n0, np.int64) if n is None else np.asarray(n, np.int64)          # each ray weighted by its return count
    u = P[:n0] - O; L = np.linalg.norm(u, axis=1); u = u / L[:, None]
    step = STEP_PER_SPACING * spacing; s = np.arange(step, TRUNC + 1e-9, step); fk, fw = np.zeros(0, np.int64), np.zeros(0, np.int64)
    for c in range(0, n0, 20000):                                    # rays in chunks
        sl = slice(c, min(c + 20000, n0)); ss = np.minimum(s[None, :], L[sl, None] - 1e-3)
        Q = P[sl, None, :] - ss[..., None] * u[sl, None, :]
        tt = D.find_simplex(Q.reshape(-1, 3)).reshape(len(ss), len(s))
        rr = np.repeat(np.arange(len(tt)), tt.shape[1]) + c; v = tt.ravel(); ok = v >= 0
        key = np.unique(rr[ok] * m + v[ok])                                    # each tetrahedron once per ray
        src += np.bincount(key % m, w8[key // m], minlength=m).astype(np.int64)
        a, b = tt[:, :-1].ravel(), tt[:, 1:].ravel(); k = (a >= 0) & (b >= 0) & (a != b)
        a, b, wk = a[k], b[k], w8[np.repeat(np.arange(c, sl.stop), tt.shape[1] - 1)][k]
        adj = (Nb[a] == b[:, None]).any(1); a, b, wk = a[adj], b[adj], wk[adj]           # crossings of a shared facet
        fk, fw = _sum_by_key(np.r_[fk, np.minimum(a, b).astype(np.int64) * m + np.maximum(a, b)], np.r_[fw, wk])   # summed per chunk: memory
        tb = D.find_simplex(P[sl] + BEHIND * u[sl]); g_ = tb >= 0; np.add.at(snk, tb[g_], w8[c:sl.stop][g_])
    i, j = np.nonzero(Nb >= 0); a, b = i, Nb[i, j]; keep = a < b; a, b = a[keep], b[keep]          # every facet once
    q = a.astype(np.int64) * m + b; pos = np.minimum(np.searchsorted(fk, q), max(len(fk) - 1, 0))
    cap = (np.where(fk[pos] == q, fw[pos], 0) if len(fk) else np.zeros(len(q), np.int64)) + SMOOTH
    S_, T_ = m, m + 1; z = np.nonzero(src)[0]; y = np.nonzero(snk)[0]
    rows = np.r_[a, b, np.full(len(z), S_), y]; cols = np.r_[b, a, z, np.full(len(y), T_)]
    data = np.r_[cap, cap, src[z], snk[y]].astype(np.int32)
    C = coo_matrix((data, (rows, cols)), shape=(m + 2, m + 2)).tocsr(); C.sum_duplicates()
    F = maximum_flow(C, S_, T_, method="dinic").flow
    R = (C - F).tocsr(); R.data[R.data < 0] = 0; R.eliminate_zeros()
    outside = np.zeros(m + 2, bool); outside[breadth_first_order(R, S_, directed=True, return_predecessors=False)] = True
    outside = outside[:m]; i, j = np.nonzero(Nb >= 0); n = Nb[i, j]; cut = ~outside[i] & outside[n]   # inside tet, outside neighbour
    face = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]); F = T[i[cut, None], face[j[cut]]]
    return P[:n0], F[(F < n0).all(1)]                                          # facets on auxiliary points dropped


def sample(V, F, rng, spacing=SPACING):
    """Points on the triangles, one per spacing^2 of area on average (stochastic rounding)."""
    if len(F) == 0:
        return np.zeros((0, 3))
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = np.floor(area / spacing ** 2 + rng.random(len(F))).astype(np.int64); t = np.repeat(np.arange(len(F)), n)
    r1, r2 = rng.random(len(t)), rng.random(len(t)); f = r1 + r2 > 1; r1[f], r2[f] = 1 - r1[f], 1 - r2[f]
    return a[t] + r1[:, None] * (b[t] - a[t]) + r2[:, None] * (c[t] - a[t])


def mesh_tile(job):
    """All methods on one tile, read from and written to disk so that the parent holds no tile: writes each method's
    samples in the tile's core as float32 and returns the triangle counts."""
    key, path, seed = job; z = np.load(path); P, O, N = z["p"], z["o"], z["n"]
    key, out, tri = _mesh_tile(key, P, O, N, seed)
    for m, X in out.items():
        np.save(path.parent.parent / "samples" / f"{key[0]}_{key[1]}_{m}.npy", np.asarray(X, np.float32))
    path.unlink()
    return key, None, tri


def _mesh_tile(key, P, O, N, seed):
    rng = np.random.default_rng(seed); lo = np.array(key) * TILE; hi = lo + TILE
    core = lambda X: np.all((X[:, :2] >= lo) & (X[:, :2] < hi), 1)
    out, tri = {"points": P[core(P)]}, {}
    if len(P) < 50:
        return key, {m: np.zeros((0, 3)) for m in METHODS[1:]} | out, tri
    import time
    meshes, tt = {}, {}
    t0 = time.time(); meshes["poisson"] = poisson(P, O); meshes["poisson_trim"] = trim(*meshes["poisson"], P); tt["poisson_s"] = time.time() - t0
    t0 = time.time(); meshes["bpa"] = bpa(P, O); tt["bpa_s"] = time.time() - t0
    t0 = time.time(); meshes["visibility"] = visibility(P, O, N); tt["visibility_s"] = time.time() - t0
    tri.update({k: round(v, 1) for k, v in tt.items()})
    for name, (V, F) in meshes.items():
        F = F[core(V[F].mean(1))]; tri[name] = int(len(F)); out[name] = sample(V, F, rng)
    return key, out, tri


def schedule(jobs, sizes):
    """Run mesh_tile on the jobs, largest first, starting a tile only while the estimated memory of the running tiles
    stays within BUDGET_GB (a tile larger than the budget runs alone). Order of results does not matter: they are
    sorted by tile key afterwards."""
    import time
    est = [GB_BASE + GB_PER_MPOINT * n_ / 1e6 for n_ in sizes]; pending = list(range(len(jobs))); running = {}; T = []
    with Pool(WORKERS, maxtasksperchild=1) as pool:
        while pending or running:
            used = sum(est[i] for i in running)
            for i in list(pending):
                if len(running) < WORKERS and (not running or used + est[i] <= BUDGET_GB):
                    running[i] = pool.apply_async(mesh_tile, (jobs[i],)); used += est[i]; pending.remove(i)
            for i in [i for i, r in running.items() if r.ready()]:
                t = running.pop(i).get(); T.append(t); log('tile', t[0], len(T), '/', len(jobs), t[2])
            time.sleep(0.5)
    return T


def boot_counts(sets, n, rng):
    """labs.ch13.floor.boot on per-block sums: sets[j] = (block keys, hit sums, counts), keys unique within a set.
    Draws and arithmetic are those of boot(), so the ratios are identical to boot() on the per-point arrays."""
    u = np.unique(np.concatenate([k for k, _, _ in sets]))
    W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=n); out = []
    for k, h, c in sets:
        i = np.searchsorted(u, k); H = np.zeros(len(u)); C = np.zeros(len(u)); H[i] = h; C[i] = c; out.append(W @ H / (W @ C))
    return out


def _agg(keys, hits):
    u, inv = np.unique(keys, return_inverse=True)
    return u, np.bincount(inv, hits.astype(float), len(u)), np.bincount(inv, None, len(u))


def score(out, keys, nb, TS, TT):
    """Precision and recall at TAU with the paired block bootstrap, tile by tile so that no tree over all samples is
    built. Precision: each sample against a tree of the whole survey. Recall: each survey point near the path against
    the samples of its own tile and of the 5 cm band of its neighbours, which hold every sample within TAU of it, so
    the answer equals a query against all samples."""
    log('scoring'); G = xyz(read_pcd(S.tls_path("kb04"))).astype(np.float64)
    path = S.interp(TS, TT, np.arange(TS[0], TS[-1], 0.5))[:, :3, 3]; path = path[np.isfinite(path[:, 0])]
    Gn = G[cKDTree(path).query(G, distance_upper_bound=15, workers=-1)[0] < 15]; gmin, gmax = G.min(0), G.max(0); tg = cKDTree(G); del G
    org = Gn[:, :2].min(0); kg = blocks(Gn, 10, org); gt = np.floor(Gn[:, :2] / TILE).astype(np.int64)
    gorder = np.lexsort((gt[:, 1], gt[:, 0])); gtk = gt[gorder]
    res = dict(n_p={}, outside={}, hits_p={}, hits_r={}, n_r=int(len(Gn))); sets_p, sets_r = [], []
    for mth in METHODS:
        parts = {tuple(k): np.load(out / "samples" / f"{k[0]}_{k[1]}_{mth}.npy") for k in keys}
        kp_, hp_ = [], []; n_out = 0
        for k, X in parts.items():
            X = X.astype(np.float64); box = np.all((X >= gmin) & (X <= gmax), 1); n_out += int((~box).sum())
            kp_.append(blocks(X[box], 10, org)); hp_.append(tg.query(X[box], distance_upper_bound=TAU, workers=-1)[0] < TAU)
        kp_, hp_ = np.concatenate(kp_), np.concatenate(hp_); sets_p.append(_agg(kp_, hp_))
        res["n_p"][mth], res["outside"][mth], res["hits_p"][mth] = int(len(hp_)), n_out, int(hp_.sum()); del kp_, hp_
        pos = {}                                                              # re-bucketed by the sample's own position:
        for X in parts.values():                                              # a large triangle's samples can leave its tile
            if len(X):
                tk = np.floor(X[:, :2] / TILE).astype(np.int64); o = np.lexsort((tk[:, 1], tk[:, 0])); tk, X = tk[o], X[o]
                cut = np.r_[0, np.nonzero(np.any(np.diff(tk, axis=0) != 0, 1))[0] + 1, len(tk)]
                for c0, c1 in zip(cut[:-1], cut[1:]):
                    pos.setdefault((int(tk[c0, 0]), int(tk[c0, 1])), []).append(X[c0:c1])
        parts = {k: np.concatenate(v) for k, v in pos.items()}; del pos
        hr = np.zeros(len(Gn), bool)
        for k in np.unique(gtk, axis=0):
            a, b = np.searchsorted(gtk[:, 0] * 10**6 + gtk[:, 1], k[0] * 10**6 + k[1], "left"), np.searchsorted(gtk[:, 0] * 10**6 + gtk[:, 1], k[0] * 10**6 + k[1], "right")
            q = gorder[a:b]; lo = k * TILE - TAU; hi = (k + 1) * TILE + TAU; near = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    Y = parts.get((int(k[0] + dx), int(k[1] + dy)))
                    if Y is not None and len(Y):
                        near.append(Y[np.all((Y[:, :2] >= lo) & (Y[:, :2] < hi), 1)])
            Y = np.concatenate(near).astype(np.float64) if near else np.zeros((0, 3))
            if len(Y):
                hr[q] = cKDTree(Y).query(Gn[q], distance_upper_bound=TAU, workers=-1)[0] < TAU
        res["hits_r"][mth] = int(hr.sum()); sets_r.append(_agg(kg, hr)); del parts
        log('scored', mth, res["hits_p"][mth] / max(res["n_p"][mth], 1), res["hits_r"][mth] / res["n_r"])
    rng = np.random.default_rng(16)
    res["bp"] = boot_counts(sets_p, nb, rng); res["br"] = boot_counts(sets_r, nb, rng)
    return res


# ---------------------------------------------------------------- known answers
def sphere(n, rng, noise=0.002):
    d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1)[:, None]; return d * (1 + rng.normal(0, noise, (n, 1)))


def m12():
    rng = np.random.default_rng(16); P = sphere(20000, rng); O = P * 3; ref = sphere(10000, rng, 0)   # origins outside
    res = {}
    for name, (V, F) in (("M1", trim(*poisson(P, O), P)), ("M2", bpa(P, O))):
        X = sample(V, F, rng, 0.001); err = np.abs(np.linalg.norm(X, axis=1) - 1); cov = (cKDTree(X).query(ref)[0] < 0.005).mean()
        res[name] = dict(within_5mm=float((err < 0.005).mean()), coverage=float(cov))
    res["M1"]["PASS"] = bool(res["M1"]["within_5mm"] >= 0.99 and res["M1"]["coverage"] >= 0.99)
    res["M2"]["PASS"] = bool(res["M2"]["within_5mm"] >= 0.99 and res["M2"]["coverage"] >= 0.95)
    return res


def room(rng):
    g = lambda a, b: np.arange(a, b + 1e-9, 0.02)
    W = []
    for x in (0.0, 4.0):
        y, z = np.meshgrid(g(0, 4), g(0, 3)); W.append(np.c_[np.full(y.size, x), y.ravel(), z.ravel()])
    for y0 in (0.0, 4.0):
        x, z = np.meshgrid(g(0, 4), g(0, 3)); W.append(np.c_[x.ravel(), np.full(x.size, y0), z.ravel()])
    for z0 in (0.0, 3.0):
        x, y = np.meshgrid(g(0, 4), g(0, 4)); W.append(np.c_[x.ravel(), y.ravel(), np.full(x.size, z0)])
    W = np.unique(np.concatenate(W), axis=0); W = W + rng.normal(0, 0.002, W.shape)
    return W


def m3():
    rng = np.random.default_rng(16); W = room(rng); E = np.array([[1.0, 2.0, 1.5], [2.0, 1.0, 1.5], [2.0, 3.0, 1.5]])
    O = E[rng.integers(0, 3, len(W))]                                    # each wall point seen from one of the three
    c = np.array([3.5, 2.0, 1.5]); K = c + rng.normal(0, 0.03, (300, 3))  # cluster 0.5 m in front of the wall x = 4
    W2 = W[(np.abs(W[:, 0] - 4) < 0.01) & (np.abs(W[:, 1] - 2) < 0.4) & (np.abs(W[:, 2] - 1.5) < 0.4)]
    P = np.r_[W, K]; Org = np.r_[O, np.repeat(E[:1], 300, 0)]
    Org[:len(W)][(np.abs(W[:, 0] - 4) < 0.01) & (np.abs(W[:, 1] - 2) < 0.4) & (np.abs(W[:, 2] - 1.5) < 0.4)] = E[0]   # seen through the cluster
    wn = np.ones(len(P), np.int64)
    wn[:len(W)][(np.abs(W[:, 0] - 4) < 0.01) & (np.abs(W[:, 1] - 2) < 0.4) & (np.abs(W[:, 2] - 1.5) < 0.4)] = 10   # seen in ten sweeps
    V, F = visibility(P, Org, wn, 0.02); X = sample(V, F, rng, 0.002)
    dw = np.min(np.abs(np.c_[X[:, 0], 4 - X[:, 0], X[:, 1], 4 - X[:, 1], X[:, 2], 3 - X[:, 2]]), 1)
    ref = room(np.random.default_rng(17))
    res = dict(within_1cm=float((dw < 0.01).mean()), coverage_2cm=float((cKDTree(X).query(ref)[0] < 0.02).mean()) if len(X) else 0.0,
               nearest_to_cluster_m=float(np.linalg.norm(X - c, axis=1).min()) if len(X) else float("nan"), wall_patch=int(len(W2)))
    res["PASS"] = bool(res["within_1cm"] >= 0.99 and res["coverage_2cm"] >= 0.95 and res["nearest_to_cluster_m"] > 0.10)
    return res


# ---------------------------------------------------------------- run
def run_all(out, smoke, idx, covered, nb, SW, TS, TT):
    res = dict(M3=m3()); log('M3', res['M3']); res.update(m12()); log('M1 M2', res['M1'], res['M2'])
    if smoke:
        kept1, R1 = build(out, idx, covered, 0.01)
        res["R1"] = dict(returns=kept1, voxels=int(sum(len(r["p"]) for r in R1)))
        res["R1"]["PASS"] = bool(res["R1"]["returns"] == 1_484_030 and res["R1"]["voxels"] == 1_426_946)
    log('build'); kept, R = build(out, idx, covered, V5); log('built', kept)
    P = np.concatenate([r["p"] for r in R]); O = np.concatenate([r["o"] for r in R]); n = np.concatenate([r["n"] for r in R])
    res["A1"] = dict(returns_read=kept, returns_in_tiles=int(sum(r["returns"] for r in R)), returns_in_voxels=int(n.sum()), voxels=len(P))
    res["A1"]["PASS"] = bool(kept == res["A1"]["returns_in_tiles"] == res["A1"]["returns_in_voxels"] and (smoke or kept == 202_706_152))
    tk = np.floor(P[:, :2] / TILE).astype(np.int64); keys = np.unique(tk, axis=0); jobs = []
    for d in ("jobs", "samples"):
        shutil.rmtree(out / d, ignore_errors=True); (out / d).mkdir()
    for s_, key in enumerate(keys):
        lo, hi = key * TILE - MARGIN, (key + 1) * TILE + MARGIN; m = np.all((P[:, :2] >= lo) & (P[:, :2] < hi), 1)
        f = out / "jobs" / f"{key[0]}_{key[1]}.npz"; np.savez(f, p=P[m], o=O[m], n=n[m])
        jobs.append((int(m.sum()), (tuple(int(x) for x in key), f, 1600 + s_)))
    del P, O, n, R, tk
    jobs.sort(key=lambda j: -j[0]); sizes = [n_ for n_, _ in jobs]; jobs = [j for _, j in jobs]
    log('meshing', len(jobs), 'tiles, workers', WORKERS, 'budget GB', BUDGET_GB)
    T = schedule(jobs, sizes)
    T.sort(key=lambda t: t[0]); shutil.rmtree(out / "jobs")
    res["triangles"] = {mth: int(sum(t[2].get(mth, 0) for t in T)) for mth in METHODS[1:]}
    res["seconds"] = {k: round(sum(t[2].get(k, 0) for t in T), 1) for k in ("poisson_s", "bpa_s", "visibility_s")}
    (out / "stage.json").write_text(json.dumps(dict(res, tiles=[[list(k), t] for k, _, t in T])))   # for --score-only
    sc = score(out, [k for k, _, _ in T], nb, TS, TT)
    return res, sc


def main(out, smoke, score_only=False):
    out = Path(out) / ("smoke" if smoke else "full"); init(out); nb = 200 if smoke else 2000
    SW, TS, TT = A.SW, A.TS, A.TT
    cov = np.nonzero(np.isfinite(S.interp(TS, TT, SW.t)[:, 0, 0]) & np.isfinite(S.interp(TS, TT, SW.t + 0.11)[:, 0, 0]))[0]
    if smoke:
        cov = cov[len(cov) // 2: len(cov) // 2 + 60]
    idx = cov; covered = set(cov.tolist())
    with RunRecord(out, dict(smoke=smoke, sweeps=len(cov), voxel_m=V5, tile_m=TILE, margin_m=MARGIN, depth=DEPTH, trim_m=TRIM, radii_m=list(RADII),
                             trunc_m=TRUNC, step_m=STEP_PER_SPACING * V5, behind_m=BEHIND, smooth=SMOOTH, spacing_m=SPACING, resamples=nb),
                   [S.tls_path("kb04"), S.seq_dir("kb04") / "raw/lidar-clouds.zip"]) as rec:
        if score_only:                                                       # meshing done by an earlier run of this code
            st = json.loads((out / "stage.json").read_text()); T = [(tuple(k), None, t) for k, t in st.pop("tiles")]; res = st
            res["score_only"] = True; sc = score(out, [k for k, _, _ in T], nb, TS, TT)
        else:
            res, sc = run_all(out, smoke, idx, covered, nb, SW, TS, TT)
        res["scores"] = {}
        for k, mth in enumerate(METHODS):
            r = dict(samples=sc["n_p"][mth], outside_survey_box=sc["outside"][mth], precision=sc["hits_p"][mth] / sc["n_p"][mth] if sc["n_p"][mth] else float("nan"),
                     recall=sc["hits_r"][mth] / sc["n_r"])
            if k:
                dp, dr = sc["bp"][k] - sc["bp"][0], sc["br"][k] - sc["br"][0]
                r.update(precision_diff=r["precision"] - res["scores"]["points"]["precision"], precision_diff_se=float(dp.std()),
                         recall_diff=r["recall"] - res["scores"]["points"]["recall"], recall_diff_se=float(dr.std()))
                r["precision_differs"] = bool(abs(r["precision_diff"]) > 1.96 * r["precision_diff_se"])
                r["recall_differs"] = bool(abs(r["recall_diff"]) > 1.96 * r["recall_diff_se"])
                r["mde_precision"] = 2.8 * r["precision_diff_se"]; r["mde_recall"] = 2.8 * r["recall_diff_se"]
            res["scores"][mth] = r
        checks = ["M1", "M2", "M3", "A1"] + (["R1"] if smoke else [])
        res["PASS"] = bool(all(res[c]["PASS"] for c in checks)); rec.extra["PASS"] = res["PASS"]
        (out / "surfaces.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv, "--score-only" in sys.argv)
