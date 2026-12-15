"""Chapter 2, the S2 failure of the sphere lab revisited with a weight from the literature.

    python -m labs.ch02.fix_sphere OUT_DIR [--smoke]

The sphere lab (labs/ch02/sphere.py) fails S2 at v = 10 and 20 cm, and its cause test found the projective distance of
grazing rays (labs/ch02/diag_sphere.py). Curless and Levoy (1996, Sec. 3) weight each range sample by the dot product of
the surface normal and the viewing direction, following Soucy and Turk, because grazing samples are the least certain.
This lab adds that weight, and nothing else, to the TSDF of Chapter 1: each sample along a ray counts cos(theta) instead
of 1, with theta the angle between the ray and the normal at its end point. The normal is not taken from the known
sphere: it is the principal-component normal of the 20 nearest end points, turned towards the sensor, as a real map
would have to estimate it.

Criteria, written before running (S1-S3 unchanged from sphere.py, on the same rays and seeds):
 S1 |R_fit - R| <= v/2 at every v
 S2 median |e| <= v/10 at every v
 S3 the meshes moved by (v/2)(1,1,1) fail S2 and pass S1
 N1 (a known answer, independent of the TSDF) the estimated normals agree with the sphere's true normals: median angle
    below 1 degree
SMOKE (--smoke): v = 5 cm, 5,000 rays per origin, all criteria the same.
Writes fix_sphere.json.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from labs.ch01.facade import grid_index, mesh_from
from labs.ch02.sphere import C, R, measure, origins, scan
from recon3d.runrec import RunRecord


def normals(p, o, k=20):
    """PCA normal of the k nearest end points, turned towards the sensor."""
    _, nb = cKDTree(p).query(p, k, workers=-1); Q = p[nb] - p[nb].mean(1, keepdims=True)
    n = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))[1][:, :, 0]
    return n * np.sign(((o - p) * n).sum(1))[:, None]


def tsdf_weighted(o, p, w, lo, hi, v, tau, chunk=200_000):
    """labs.ch01.facade.tsdf with a weight per ray (Curless and Levoy, 1996, Eq. 3-4)."""
    shape = tuple(np.ceil((hi - lo) / v).astype(int)); S_ = np.zeros(np.prod(shape)); W = np.zeros(np.prod(shape))
    ks = np.arange(-tau, tau + 1e-9, v / 2)
    for c in range(0, len(p), chunk):
        oo, pp, ww = o[c:c + chunk], p[c:c + chunk], w[c:c + chunk]
        u = pp - oo; u /= np.linalg.norm(u, axis=1, keepdims=True)
        x = (pp[:, None, :] + u[:, None, :] * ks[None, :, None]).reshape(-1, 3); sd = np.tile(-ks, len(pp)); wk = np.repeat(ww, len(ks))
        idx, ok = grid_index(x, v, lo, shape)
        S_ += np.bincount(idx, (wk * sd)[ok], len(S_)); W += np.bincount(idx, wk[ok], len(W))
    D = np.where(W > 0, S_ / np.where(W > 0, W, 1), tau).reshape(shape)
    return D, W.reshape(shape)


def run(v, n_per_origin, seed=0):
    rng = np.random.default_rng(seed); tau = 3 * v
    o, p = map(np.concatenate, zip(*(scan(org, n_per_origin, rng) for org in origins())))
    n = normals(p, o); true_n = (p - C) / R
    ang = np.degrees(np.arccos(np.clip((n * true_n).sum(1), -1, 1)))
    u = p - o; u /= np.linalg.norm(u, axis=1, keepdims=True); w = np.clip(-(u * n).sum(1), 0, 1)
    lo, hi = C - (R + tau + 2 * v), C + (R + tau + 2 * v)
    t0 = time.time(); D, W = tsdf_weighted(o, p, w, lo, hi, v, tau); vs, fs = mesh_from(D, W, lo, v); dt = time.time() - t0
    ok = measure(vs.astype(np.float64), v); bad = measure(vs.astype(np.float64) + v / 2, v)
    s1, s2 = ok["fit_err_m"] <= v / 2, ok["median_abs_m"] <= v / 10
    s3 = bad["median_abs_m"] > v / 10 and bad["fit_err_m"] <= v / 2
    return dict(v=v, tau=tau, rays=len(p), faces=len(fs), seconds=round(dt, 1), mesh=ok, shifted=bad,
                normal_err_deg_median=float(np.median(ang)), normal_err_deg_p99=float(np.percentile(ang, 99)),
                weight_mean=float(w.mean()), S1=bool(s1), S2=bool(s2), S3=bool(s3), N1=bool(np.median(ang) < 1))


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full")
    cfg = dict(R=R, C=C.tolist(), origins=12, rays_per_origin=5_000 if smoke else 40_000, seed=0, tau_voxels=3, knn=20,
               weight="cos(theta), Curless and Levoy 1996", voxels=[0.05] if smoke else [0.02, 0.05, 0.10, 0.20])
    with RunRecord(out, cfg) as rec:
        rows = [run(v, cfg["rays_per_origin"]) for v in cfg["voxels"]]
        res = dict(cfg, rows=rows, PASS=all(r["S1"] and r["S2"] and r["S3"] and r["N1"] for r in rows)); rec.extra["PASS"] = res["PASS"]
        (out / "fix_sphere.json").write_text(json.dumps(res, indent=1))
    for r in rows:
        print(r["v"], round(r["mesh"]["median_abs_m"] * 1e3, 2), "mm", round(r["mesh"]["mean_m"] * 1e3, 2), r["S1"], r["S2"], r["S3"], r["N1"], round(r["normal_err_deg_median"], 3))
    print("PASS", res["PASS"])


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
