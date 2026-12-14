"""Chapter 2 lab: integrate a synthetic sphere and recover its radius.

    python -m labs.ch02.sphere OUT_DIR [--smoke]

Scene: a sphere of radius R = 1 m centred at C, scanned without noise from the 12 vertices of an icosahedron 4 m from
C. Every ray hits the sphere (directions drawn uniformly over the cone the sphere subtends), and the end point is the
exact ray-sphere intersection. The rays are fused by the TSDF of Chapter 1 (labs.ch01.facade.tsdf and mesh_from,
truncation 3 voxels) at voxel sizes v = 2, 5, 10 and 20 cm.

Measures, on the mesh vertices x_i:
  fit radius     least-squares sphere with free centre (algebraic fit), |R_fit - R|
  radial error   e_i = |x_i - C| - R with the known centre: median |e|, 99th percentile |e|, mean e

Answerability, before building: the error to detect is a half-voxel offset of the whole surface, which moves vertices
by (v/2)(1,1,1) . n, a median of about 0.43 v. Linear interpolation of the sphere's distance field between voxel
centres is off by at most v^2 / (8R) (0.3 mm at v = 5 cm). With thousands of vertices per mesh the effect is several
hundred times the floor: answerable. A free-centre fit, however, cannot see a translation at all, so the course's
first criterion (S1) is blind to this bug; S2 and the negative control S3 are added for that reason.

Criteria, written before running (S1 is the course outline's):
 S1 |R_fit - R| <= v/2 at every v.
 S2 median |e| <= v/10 at every v.
 S3 negative control: the same meshes moved by (v/2)(1,1,1) must FAIL S2 at every v, and pass S1 (a fit cannot see it).
 Prediction, not a criterion: median |e| below v^2 / (8R).
 Result of the smoke run: S1-S3 passed, the prediction did not (3.4 mm against 0.31 mm at v = 5 cm, mean e +2.9 mm).
 Cause test (v = 5 cm): exact distances at the voxel centres meshed by the same mesh_from give 0.09 mm, so the
 prediction holds for meshing; the samples of tsdf() carrying their exact distance give 1.44 mm (a sample is binned
 into the voxel it falls in but stands for the voxel centre); the projective distance brings it to 3.39 mm, and the
 bias grows with the truncation (+1.0, +2.9, +9.0 mm at tau = 1.5, 3, 6 v). Both references are now reported per row:
 'floor' (exact distances at voxel centres) and 'behind_outside', the share of samples placed behind the surface along
 their ray that lie outside the sphere, where tsdf() records them as inside.
 Result of the full run: S1 and S3 pass at every v; S2 FAILS at v = 10 cm (11.5 mm > 10 mm) and 20 cm (44 mm > 20 mm).
 Not waived. Cause tests in labs/ch02/diag_sphere.py: rays leaving the sphere again within tau are rare (behind_outside
 0.2 % at 5 cm), so that is not the cause. Dropping the 25 % of rays with incidence above 60 degrees cuts the median
 error from 3.1 to 1.05 mm (5 cm), 11.5 to 2.7 mm (10 cm) and 44 to 12.6 mm (20 cm): the projective distance of grazing
 rays, whose error from the true distance grows as k^2 sin^2(theta) / (2R), is the main cause.
SMOKE (--smoke): v = 5 cm only, 5,000 rays per origin instead of 40,000; S1-S3 evaluated the same way.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from labs.ch01.facade import mesh_from, tsdf
from recon3d.runrec import RunRecord

R, C = 1.0, np.array([0.3, -0.2, 1.7])          # an off-grid centre, so no vertex sits on a voxel corner by construction
PHI = (1 + 5 ** 0.5) / 2


def origins(d=4.0):
    v = np.array([(0, s1, s2 * PHI) for s1 in (-1, 1) for s2 in (-1, 1)] + [(s1, s2 * PHI, 0) for s1 in (-1, 1) for s2 in (-1, 1)]
                 + [(s2 * PHI, 0, s1) for s1 in (-1, 1) for s2 in (-1, 1)], float)
    return C + d * v / np.linalg.norm(v, axis=1, keepdims=True)


def scan(o, n, rng):
    """n rays from o, uniform in solid angle over the cone that just contains the sphere; exact hits."""
    w = C - o; d = np.linalg.norm(w); w /= d
    a = np.cross(w, [0, 0, 1] if abs(w[2]) < 0.9 else [1, 0, 0]); a /= np.linalg.norm(a); b = np.cross(w, a)
    ct = rng.uniform(np.sqrt(1 - (R / d) ** 2), 1, n); st = np.sqrt(1 - ct ** 2); ph = rng.uniform(0, 2 * np.pi, n)
    u = ct[:, None] * w + (st * np.cos(ph))[:, None] * a + (st * np.sin(ph))[:, None] * b
    q = (C - o) @ u.T; t = q - np.sqrt(np.maximum(q ** 2 - (d ** 2 - R ** 2), 0))
    return np.repeat(o[None], n, 0), o + t[:, None] * u


def fit_sphere(x):
    A = np.c_[2 * x, np.ones(len(x))]; s = np.linalg.lstsq(A, (x ** 2).sum(1), rcond=None)[0]
    return float(np.sqrt(s[3] + s[:3] @ s[:3]))


def measure(vs, v):
    e = np.linalg.norm(vs - C, axis=1) - R; ae = np.abs(e)
    return dict(n_vertices=len(vs), fit_err_m=abs(fit_sphere(vs) - R), median_abs_m=float(np.median(ae)),
                p99_abs_m=float(np.percentile(ae, 99)), mean_m=float(e.mean()))


def run(v, n_per_origin, seed=0):
    rng = np.random.default_rng(seed); tau = 3 * v
    o, p = map(np.concatenate, zip(*(scan(org, n_per_origin, rng) for org in origins())))
    lo, hi = C - (R + tau + 2 * v), C + (R + tau + 2 * v)
    t0 = time.time(); D, W, _ = tsdf(o, p, lo, hi, v, tau); vs, fs = mesh_from(D, W, lo, v); dt = time.time() - t0
    ok = measure(vs.astype(np.float64), v); bad = measure(vs.astype(np.float64) + v / 2, v)
    shape = D.shape; g = np.stack(np.meshgrid(*[lo[i] + v * (np.arange(shape[i]) + 0.5) for i in range(3)], indexing="ij"), -1)
    sd = np.linalg.norm(g - C, axis=-1) - R; floor = measure(mesh_from(np.clip(sd, -tau, tau), (np.abs(sd) <= tau).astype(float), lo, v)[0].astype(np.float64), v)
    u = p - o; u /= np.linalg.norm(u, axis=1, keepdims=True); ks = np.arange(v / 2, tau + 1e-9, v / 2)
    behind = np.linalg.norm(p[:, None] + u[:, None] * ks[None, :, None] - C, axis=-1) > R
    s1, s2 = ok["fit_err_m"] <= v / 2, ok["median_abs_m"] <= v / 10
    s3 = bad["median_abs_m"] > v / 10 and bad["fit_err_m"] <= v / 2
    return dict(v=v, tau=tau, rays=len(p), faces=len(fs), seconds=round(dt, 1), mesh=ok, shifted=bad, floor=floor,
                behind_outside=float(behind.mean()), behind_outside_at_tau=float(behind[:, -1].mean()),
                predicted_bound_m=v ** 2 / (8 * R), S1=bool(s1), S2=bool(s2), S3=bool(s3))


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full")
    cfg = dict(R=R, C=C.tolist(), origins=12, rays_per_origin=5_000 if smoke else 40_000, seed=0, tau_voxels=3,
               voxels=[0.05] if smoke else [0.02, 0.05, 0.10, 0.20])
    with RunRecord(out, cfg) as rec:
        rows = [run(v, cfg["rays_per_origin"]) for v in cfg["voxels"]]
        res = dict(cfg, rows=rows, PASS=all(r["S1"] and r["S2"] and r["S3"] for r in rows)); rec.extra["PASS"] = res["PASS"]
        (out / "sphere.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
