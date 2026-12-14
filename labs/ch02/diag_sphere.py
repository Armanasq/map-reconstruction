"""Cause tests for the sphere lab's S2 failure (labs/ch02/sphere.py), kept runnable.

    python -m labs.ch02.diag_sphere OUT.json

T1 (v = 5 cm, tau = 3 v): what each step of tsdf() adds, on the same rays.
   floor      exact distances at the voxel centres, meshed by mesh_from
   binned     the samples of tsdf(), each carrying its exact distance (binning alone)
   projective tsdf() itself, at tau = 1.5, 3 and 6 v
T2 (v = 5, 10, 20 cm): tsdf() on all rays, and on the rays whose incidence angle is below 60 and 37 degrees
   (cos >= 0.5, 0.8). A test of the mechanism, not a fix: the projective distance along a ray at incidence theta is off
   from the true distance by about k^2 sin^2(theta) / (2R) (k the distance along the ray, R the radius), which grows
   with the truncation and is largest for grazing rays.
"""
import json, sys
from pathlib import Path
import numpy as np
from labs.ch01.facade import grid_index, mesh_from, tsdf
from labs.ch02.sphere import C, R, measure, origins, scan


def rays(n):
    rng = np.random.default_rng(0)
    o, p = map(np.concatenate, zip(*(scan(org, n, rng) for org in origins())))
    return o, p


def box(v, tau): return C - (R + tau + 2 * v), C + (R + tau + 2 * v)


def mesh_err(D, W, lo, v):
    m = measure(mesh_from(D, W, lo, v)[0].astype(np.float64), v)
    return dict(median_abs_mm=m["median_abs_m"] * 1e3, mean_mm=m["mean_m"] * 1e3, p99_abs_mm=m["p99_abs_m"] * 1e3)


def binned_exact(o, p, v, tau):
    lo, hi = box(v, tau); shape = tuple(np.ceil((hi - lo) / v).astype(int)); n = int(np.prod(shape))
    ks = np.arange(-tau, tau + 1e-9, v / 2); u = p - o; u /= np.linalg.norm(u, axis=1, keepdims=True)
    x = (p[:, None] + u[:, None] * ks[None, :, None]).reshape(-1, 3); val = np.linalg.norm(x - C, axis=1) - R
    idx, ok = grid_index(x, v, lo, shape); S = np.bincount(idx, val[ok], n); W = np.bincount(idx, minlength=n).astype(float)
    return mesh_err(np.where(W > 0, S / np.maximum(W, 1), tau).reshape(shape), W.reshape(shape), lo, v)


def main(out):
    o, p = rays(40_000); res = {}
    v = 0.05; tau = 3 * v; lo, hi = box(v, tau); shape = tuple(np.ceil((hi - lo) / v).astype(int))
    g = np.stack(np.meshgrid(*[lo[i] + v * (np.arange(shape[i]) + 0.5) for i in range(3)], indexing="ij"), -1)
    sd = np.linalg.norm(g - C, axis=-1) - R
    res["T1"] = dict(floor=mesh_err(np.clip(sd, -tau, tau), (np.abs(sd) <= tau).astype(float), lo, v), binned=binned_exact(o, p, v, tau))
    for k in (1.5, 3, 6):
        lo, hi = box(v, k * v); D, W, _ = tsdf(o, p, lo, hi, v, k * v); res["T1"][f"projective_tau_{k}v"] = mesh_err(D, W, lo, v)
    u = p - o; u /= np.linalg.norm(u, axis=1, keepdims=True); cos = -(u * (p - C) / R).sum(1); res["T2"] = {}
    for v in (0.05, 0.10, 0.20):
        tau = 3 * v; lo, hi = box(v, tau)
        for cmin in (0.0, 0.5, 0.8):
            m = cos >= cmin; D, W, _ = tsdf(o[m], p[m], lo, hi, v, tau)
            res["T2"][f"v{v:.2f}_cos{cmin:.1f}"] = dict(rays=int(m.sum()), **mesh_err(D, W, lo, v))
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
