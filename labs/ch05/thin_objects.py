"""Chapter 5: which points labelled thin lie in pole-like or rail-like objects, and what the two outlier filters take there.

    python -m labs.ch05.thin_objects CH01_RUN LABELS_NPZ OUT.json

LABELS_NPZ is written by labs/ch05/classify.py. Thin points within 12 cm of each other are joined into groups (12 cm is
three times the survey's 4 cm voxel). A group counts as long if its extent along its main direction is at least 0.5 m
and at least 5 times its extent along the second. No reference labels exist, so this is a rule about shape and does not
say what an object is.
The filters are those of labs/ch05/geometry.py: statistical (mean distance to 16 neighbours above the global mean plus 2
standard deviations) and radius (fewer than 8 neighbours within 10 cm).

Written before the run
  Z1 the shares removed over all thin points equal the published 47.47 % and 64.22 % within 0.1 percentage points
  Z2 (known answer) on made-up points a pole of 2 m, a compact ball of 10 cm and five single points give one long
     group, and the shares of the points in it are exact
  Expected: long groups lose at least as much as the rest, since a line has 4 neighbours within 10 cm
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

JOIN, LONG, SLIM = 0.12, 0.5, 5.0


def groups(q):
    """Group number of every point, and for every group its size and extents along its two main directions."""
    pr = cKDTree(q).query_pairs(JOIN, output_type="ndarray"); n, c = connected_components(coo_matrix((np.ones(len(pr)), pr.T), (len(q),) * 2), False)
    size = np.bincount(c, minlength=n); ext = np.zeros((n, 2)); up = np.zeros(n)
    for j in np.nonzero(size >= 3)[0]:
        z = q[c == j]; z = z - z.mean(0); vt = np.linalg.svd(z, full_matrices=False)[2]; e = z @ vt.T; ext[j] = np.ptp(e[:, 0]), np.ptp(e[:, 1]); up[j] = abs(vt[0, 2])
    return c, size, ext, up


def is_long(ext):
    return (ext[:, 0] >= LONG) & (ext[:, 0] >= SLIM * ext[:, 1])


def known_answer():
    rng = np.random.default_rng(5); pole = np.c_[np.zeros((50, 2)), np.arange(50) * 0.04] + rng.normal(0, 0.005, (50, 3))
    ball = [5, 0, 0] + rng.uniform(-0.05, 0.05, (40, 3)); single = np.c_[np.arange(5) + 10.0, np.zeros((5, 2))]
    c, size, ext, _ = groups(np.r_[pole, ball, single]); L = is_long(ext)
    return dict(groups=len(size), long_groups=int(L.sum()), long_points=int(L[c].sum()), PASS=bool(len(size) == 7 and L.sum() == 1 and L[c][:50].all() and not L[c][50:].any()))


def main(run, labels, out):
    lab = np.load(labels)["label"]; x = np.load(Path(run) / "tls.npz")["xyz"].astype(np.float64); assert len(lab) == len(x)
    tree = cKDTree(x); mean = np.empty(len(x), np.float32); th = np.nonzero(lab == 3)[0]
    for i in range(0, len(x), 500_000):
        mean[i:i + 500_000] = tree.query(x[i:i + 500_000], k=17, workers=2)[0][:, 1:].mean(1)
    q = x[th]; sor = mean[th] > mean.mean(dtype=np.float64) + 2 * mean.std(dtype=np.float64)
    ror = tree.query_ball_point(q, 0.10, return_length=True, workers=2) - 1 < 8
    c, size, ext, up = groups(q); L = is_long(ext); m = L[c]; small = size[c] < 10
    part = lambda k: dict(points=int(k.sum()), share=float(k.mean()), sor=float(sor[k].mean()), ror=float(ror[k].mean()))
    res = dict(Z2=known_answer(), all=part(np.ones(len(q), bool)), long=part(m), rest=part(~m), small_groups=part(small), groups=len(size), long_groups=int(L.sum()),
               long_upright=float((up[L] > 0.9).mean()), long_upright_points=float((up[c[m]] > 0.9).mean()))
    res["Z1"] = dict(PASS=bool(abs(res["all"]["sor"] - 0.4747) < 0.001 and abs(res["all"]["ror"] - 0.6422) < 0.001))
    res["PASS"] = bool(res["Z1"]["PASS"] and res["Z2"]["PASS"]); Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
