"""Chapter 20: cause test for S1 (plane slope -0.606, outside -0.5 +- 0.1).

    python -W error -m labs.ch20.diag_s1

Hypothesis: the law error ~ sigma / sqrt(n) holds per voxel, and the slope against the total number of returns is
steeper because at k = 32 a voxel holds few updates (about 3) and their number varies, so the median error is set by
the voxels with the fewest. Test, on the same plane and subsets as S1: for every mesh vertex take the update count W
of the voxel that holds it. If the hypothesis holds, the median of |z - z0| * sqrt(W) is about the same at every level
(within 15 %), while the median of |z - z0| alone falls by more than sqrt(32 / 4) = 2.83 from k = 32 to k = 4.
Result (16 Dec): not as stated. The scaled error is 8.30, 8.11 and 8.21 mm at k = 16, 8 and 4 (8.83 at k = 1), but
10.02 mm at k = 32, where the median voxel holds 5 updates and the 10th percentile 2, and the mesh has 4,782 vertices
against 3,969 to 4,073 at the other levels. The law holds per voxel from k = 16 down; the lowest level adds noise
crossings and 22 % more error, and that point steepens the slope. Over k = 16 to 4 the slope is -0.52. S1 stays failed.
"""
import json
import numpy as np
import labs.ch15.accumulate as A
import labs.ch18.fusion as F


def main():
    rng = np.random.default_rng(20); o, p = F.plane(rng, sigma=0.01); lo, hi = np.array([-200, -200]), np.array([200, 200])
    res = {}
    for k in (32, 16, 8, 4, 1):
        sel = np.arange(len(p)) % k == 0; key, D, W, _ = F.fuse(o[sel], p[sel], "proj", lo, hi)
        Vt, Ft = F.mesh(key, D, W, lo + 1, hi - 1); vs = Vt[np.unique(Ft)]; vs = vs[np.all(np.abs(vs[:, :2]) < 1.5, 1)]
        kv = A.pack(np.floor(vs / F.V).astype(np.int64)); i = np.searchsorted(key, kv); i[i == len(key)] = 0
        w = np.where(key[i] == kv, W[i], np.nan); e = np.abs(vs[:, 2] - 0.013); ok = np.isfinite(w)
        res[k] = dict(returns=int(sel.sum()), median_abs_mm=1e3 * float(np.median(e)), median_W=float(np.median(w[ok])),
                      W_p10=float(np.percentile(w[ok], 10)), scaled_mm=1e3 * float(np.median(e[ok] * np.sqrt(w[ok]))),
                      vertices_with_W=int(ok.sum()), vertices=int(len(vs)))
    sc = [res[k]["scaled_mm"] for k in (32, 16, 8, 4)]
    res["holds"] = bool(max(sc) / min(sc) <= 1.15 and res[32]["median_abs_mm"] / res[4]["median_abs_mm"] > 2.83)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
