"""Local geometry of point clouds and meshes (Chapter 5): neighbourhood PCA, a four-way structure label, point-to-triangle
distance, the edges and connected pieces of a triangle mesh.

Labels: 0 unlabelled (fewer than MIN_N neighbours), 1 planar, 2 edge, 3 thin, 4 vegetated. They are stored as uint8
next to the points they describe and reused by every evaluation in the course.
"""
import numpy as np

K, RADIUS, MIN_N = 32, 0.25, 10
NAMES = {0: "unlabelled", 1: "planar", 2: "edge", 3: "thin", 4: "vegetated"}


def local_pca(x, tree, k=K, radius=RADIUS, chunk=500_000):
    """Eigenvalues (descending) and the smallest eigenvector of the covariance of the k nearest neighbours within
    `radius` of each point of x (x itself is the first neighbour when it belongs to the tree). Returns lam (N, 3),
    normal (N, 3), n (N,)."""
    lam = np.zeros((len(x), 3)); nrm = np.zeros((len(x), 3)); cnt = np.zeros(len(x), np.int32); data = tree.data
    for s in range(0, len(x), chunk):
        d, i = tree.query(x[s:s + chunk], k=k, distance_upper_bound=radius, workers=-1)
        ok = np.isfinite(d); i = np.where(ok, i, 0); w = ok.astype(float); n = w.sum(1)
        P = data[i]; mu = (P * w[..., None]).sum(1) / np.maximum(n, 1)[:, None]
        Q = (P - mu[:, None]) * w[..., None]
        C = np.einsum("nki,nkj->nij", Q, Q) / np.maximum(n, 1)[:, None, None]
        e, v = np.linalg.eigh(C)                                                   # ascending
        lam[s:s + chunk] = np.maximum(e[:, ::-1], 0); nrm[s:s + chunk] = v[:, :, 0]; cnt[s:s + chunk] = n
    return lam, nrm, cnt


def label(lam, n, flat=0.004, thin=0.02, scatter=0.4):
    """Four-way structure label from neighbourhood eigenvalues. Thresholds in metres (standard deviations) except
    `scatter`, a ratio: thin if the cross-section sd s2 < thin and s1 >= 2.5 s2; planar if s3 < flat; vegetated if
    lam3 / lam1 >= scatter; edge otherwise."""
    s = np.sqrt(lam); out = np.full(len(lam), 2, np.uint8)
    S = lam[:, 2] / np.maximum(lam[:, 0], 1e-30)
    out[S >= scatter] = 4
    out[s[:, 2] < flat] = 1
    out[(s[:, 1] < thin) & (s[:, 0] >= 2.5 * s[:, 1])] = 3
    out[n < MIN_N] = 0
    return out


def _on_segment(p, a, b):
    d = b - a; t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-300), 0, 1); return a + t[:, None] * d


def point_triangle(p, a, b, c):
    """Closest point on triangle abc to each point p (all arrays (N, 3)), by Voronoi regions of the vertices, edges
    and face (Ericson, Real-Time Collision Detection, 5.1.5). Returns the closest points. A triangle without area has no
    regions to tell apart (the tests all read 0); its closest point is the nearest one on its three edges."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b; d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c; d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4
    den = va + vb + vc; den = np.where(den == 0, 1e-300, den)
    v, w = vb / den, vc / den
    out = a + ab * v[:, None] + ac * w[:, None]                                    # inside the face
    def put(mask, val):
        out[mask] = val[mask]
    t = d1 / np.where(d1 - d3 == 0, 1e-300, d1 - d3)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * t[:, None])                    # edge ab
    t = d2 / np.where(d2 - d6 == 0, 1e-300, d2 - d6)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * t[:, None])                    # edge ac
    t = (d4 - d3) / np.where((d4 - d3) + (d5 - d6) == 0, 1e-300, (d4 - d3) + (d5 - d6))
    put((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), b + (c - b) * t[:, None])     # edge bc
    put((d1 <= 0) & (d2 <= 0), a); put((d3 >= 0) & (d4 <= d3), b); put((d6 >= 0) & (d5 <= d6), c)   # vertices
    flat = np.nonzero(np.linalg.norm(np.cross(ab, ac), axis=1) <= 1e-10 * np.maximum((ab * ab).sum(1), (ac * ac).sum(1)))[0]
    if len(flat):                                                                   # no area: the nearest of the three edges
        p, a, b, c = p[flat], a[flat], b[flat], c[flat]
        e = np.stack([_on_segment(p, a, b), _on_segment(p, b, c), _on_segment(p, c, a)])
        out[flat] = e[((e - p) ** 2).sum(2).argmin(0), np.arange(len(flat))]
    return out


def mesh_edges(f):
    """The distinct edges (m, 2) of the triangles f (n, 3), the smaller index first, and how many triangles use each."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1); return np.unique(e, axis=0, return_counts=True)


def mesh_components(f):
    """For each triangle the number of its piece, 0, 1, ...; triangles that share an edge are in one piece (union-find)."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1); parent = list(range(len(f))); seen = {}

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for k, side in enumerate(map(tuple, e.tolist())):
        t = k % len(f); parent[root(t)] = root(seen.setdefault(side, t))
    return np.unique([root(t) for t in range(len(f))], return_inverse=True)[1]
