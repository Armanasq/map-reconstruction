"""Tests for recon3d.geom and the mesh bookkeeping of Chapter 5, on shapes whose answers are known by hand.

    python -m pytest tests            or            python tests/test_ch05.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recon3d import geom                                             # noqa: E402
from labs.ch05.geometry import components                            # noqa: E402

A, B, C = np.array([0.0, 0, 0]), np.array([1.0, 0, 0]), np.array([0.0, 1, 0])


def closest(p):
    p = np.atleast_2d(np.asarray(p, float)); n = len(p)
    return geom.point_triangle(p, np.tile(A, (n, 1)), np.tile(B, (n, 1)), np.tile(C, (n, 1)))


def test_point_triangle_hand_cases():
    cases = {(0.25, 0.25, 2.0): (0.25, 0.25, 0),                     # above the face
             (0.5, -1.0, 3.0): (0.5, 0, 0),                          # beyond edge ab
             (1.0, 1.0, 0.0): (0.5, 0.5, 0),                         # beyond edge bc
             (-1.0, 0.3, 0.0): (0, 0.3, 0),                          # beyond edge ac
             (2.0, -1.0, 0.0): (1, 0, 0),                            # vertex b
             (-1.0, -1.0, -1.0): (0, 0, 0),                          # vertex a
             (-0.5, 3.0, 1.0): (0, 1, 0)}                            # vertex c
    got = closest(list(cases))
    assert np.abs(got - np.array(list(cases.values()))).max() < 1e-12


def test_point_triangle_beats_dense_sampling():
    rng = np.random.default_rng(5); p = rng.uniform(-1.5, 2.5, (300, 3))
    u, v = np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 1, 201)); keep = u + v <= 1
    S = np.c_[u[keep], v[keep], np.zeros(keep.sum())]                # the triangle sampled every 5 mm
    q = closest(p); d = np.linalg.norm(p - q, axis=1)
    dense = np.array([np.linalg.norm(S - x, axis=1).min() for x in p])
    assert np.all(q[:, 2] == 0) and np.all(q[:, :2] >= -1e-12) and np.all(q[:, :2].sum(1) <= 1 + 1e-12)
    assert np.all(d <= dense + 1e-12) and np.all(dense - d < 0.005)


def labels_of(p, flat=0.004, thin=0.02, scatter=0.4):
    lam, _, n = geom.local_pca(p, cKDTree(p)); return geom.label(lam, n, flat, thin, scatter)


def test_labels_on_simple_shapes():
    rng = np.random.default_rng(6); g = np.arange(0, 2, 0.04)
    plane = np.c_[np.stack(np.meshgrid(g, g), -1).reshape(-1, 2), np.zeros(len(g) ** 2)] + rng.normal(0, 0.001, (len(g) ** 2, 3))
    centre = np.all(np.abs(plane[:, :2] - 1) < 0.5, 1)
    assert (labels_of(plane)[centre] == 1).all()
    z = np.arange(0, 2, 0.02); wire = np.c_[np.zeros_like(z), np.zeros_like(z), z] + rng.normal(0, 0.001, (len(z), 3))
    assert (labels_of(wire)[(z > 0.3) & (z < 1.7)] == 3).all()
    ball = rng.normal(size=(20000, 3)); ball *= 0.6 * rng.uniform(0, 1, (20000, 1)) ** (1 / 3) / np.linalg.norm(ball, axis=1, keepdims=True)
    lb = labels_of(ball)[np.linalg.norm(ball, axis=1) < 0.4]          # 32 isotropic neighbours: lam3/lam1 has a median
    assert (lb == 4).mean() > 0.8 and not np.isin(lb, (1, 3)).any()   # near 0.53 and 13 % of them fall below 0.4 (edge)
    floor = np.c_[np.stack(np.meshgrid(g, g), -1).reshape(-1, 2), np.zeros(len(g) ** 2)]
    wall = np.c_[np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)[:, [0]], np.zeros(len(g) ** 2), np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)[:, [1]]]
    corner = np.r_[floor, wall[wall[:, 2] > 0]] + rng.normal(0, 0.001, (len(floor) + (wall[:, 2] > 0).sum(), 3))
    near = (np.abs(corner[:, 1]) < 0.03) & (np.abs(corner[:, 2]) < 0.03) & (corner[:, 0] > 0.3) & (corner[:, 0] < 1.7)
    assert (labels_of(corner)[near] == 2).all()
    sparse = np.c_[np.arange(5) * 1.0, np.zeros(5), np.zeros(5)]      # one point per metre: fewer than MIN_N neighbours
    assert (labels_of(sparse) == 0).all()


def test_local_pca_matches_brute_force():
    rng = np.random.default_rng(7); p = rng.uniform(0, 1, (3000, 3)) * [1, 1, 0.1]
    lam, nrm, n = geom.local_pca(p, cKDTree(p), k=20, radius=0.2)
    for i in rng.choice(len(p), 50, replace=False):
        d = np.linalg.norm(p - p[i], axis=1); o = np.argsort(d)[:20]; o = o[d[o] <= 0.2]
        e, v = np.linalg.eigh(np.cov(p[o].T, bias=True))
        assert n[i] == len(o) and np.abs(lam[i] - e[::-1]).max() < 1e-12 and abs(abs(nrm[i] @ v[:, 0]) - 1) < 1e-9


def test_components_and_edges():
    f = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]])                  # a quad of two triangles and a lone triangle
    ncomp, boundary, nonmanifold, nedges = components(f)
    assert (ncomp, boundary, nonmanifold, nedges) == (2, 7, 0, 8)
    fan = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])                # three triangles on one edge
    assert components(fan)[2] == 1 and components(fan)[0] == 1
    assert geom.mesh_components(f).tolist() == [0, 0, 1]
    chain = np.array([[0, 1, 2], [5, 6, 7], [3, 4, 5], [2, 1, 3], [3, 4, 2], [4, 5, 6]])     # all joined, listed out of order
    assert geom.mesh_components(chain).max() == 0
    bow = np.array([[0, 1, 2], [2, 3, 4]]); assert geom.mesh_components(bow).max() == 1     # a shared corner is no shared edge


def test_point_triangle_without_area():
    """A triangle whose corners coincide or lie on a line is a segment, or a point; the answer is the nearest point on it."""
    p = np.array([[1.0, 1, 0]]); at = lambda *t: geom.point_triangle(p, *(np.array([v], float) for v in t))[0]
    O, X = [0, 0, 0], [2, 0, 0]                                       # the segment from O to X; p stands over its middle
    for tri in ((O, X, X), (O, O, X), (O, X, O), (X, O, O), (O, X, [0.5, 0, 0]), (O, [0.5, 0, 0], X), ([0.5, 0, 0], O, X)):
        assert np.allclose(at(*tri), [1, 0, 0], atol=1e-12), (tri, at(*tri))
    assert np.allclose(at(X, X, X), X)
    rng = np.random.default_rng(5); n = 2000; q, a, b = (rng.normal(size=(n, 3)) for _ in range(3)); c = a + rng.uniform(-1, 2, (n, 1)) * (b - a)
    S = np.concatenate([(a + s * (e - a))[None] for e in (b, c) for s in np.linspace(0, 1, 401)] + [(b + s * (c - b))[None] for s in np.linspace(0, 1, 401)])
    dense = np.linalg.norm(S - q, axis=2).min(0); d = np.linalg.norm(geom.point_triangle(q, a, b, c) - q, axis=1)
    assert np.all(d <= dense + 1e-9) and np.all(dense - d < 0.02)


def test_triangles_without_area_come_from_voxels_that_are_exactly_zero():
    from labs.ch01 import facade as F
    rng = np.random.default_rng(0); n = 2000; hit = np.c_[rng.uniform(-1, 1, n), np.zeros(n), rng.uniform(1, 3, n)]
    org = np.c_[rng.uniform(-1, 1, n), rng.uniform(2, 4, n), rng.uniform(1, 3, n)]; u = hit - org; r = np.linalg.norm(u, axis=1)
    p = org + u / r[:, None] * (r + rng.normal(0, 0.02, n))[:, None]; lo, hi = np.array([-1.5, -1.0, 0.5]), np.array([1.5, 1.0, 3.5])
    D, W, _ = F.tsdf(org, p, lo, hi); zero = (W > 0) & (np.abs(D) < 1e-12)

    def areas(**k):
        v, f = F.mesh_from(D, W, lo, **k); v = v.astype(np.float64); return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    a, b = areas(), areas(allow_degenerate=False)
    assert zero.sum() > 50 and (a <= 1e-12).sum() > 50                 # the cause and the effect are both present
    assert (b <= 1e-12).sum() <= 0.01 * (a <= 1e-12).sum() and abs(a.sum() - b.sum()) < 1e-5 * a.sum()        # same surface without them
    D[zero] = 1e-4; assert (areas() <= 1e-12).sum() == 0               # 0.1 mm away from zero, none


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn(); print("ok", k)
