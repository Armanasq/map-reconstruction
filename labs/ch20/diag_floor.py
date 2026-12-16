"""Chapter 20: cause test for S3 (noise-free snapped returns at a median 7.6 mm from the survey, criterion 5 mm).

    python -W error -m labs.ch20.diag_floor RUNS_DIR [--smoke]

Hypothesis: a point that lies exactly on a surveyed surface is still several millimetres from the nearest point of
the 1 cm survey, so distance to the nearest survey point has a floor. Test: hold out 1 % of the survey points of the
largest square of the region and measure their distance to the remaining points, to the nearest point and to the plane
fitted to the 16 nearest within 10 cm. If the hypothesis holds, the nearest-point median of the held-out points is
within 2 mm of S3's 7.6 mm, and their point-to-plane median is far smaller. The snapped returns are measured the same
two ways.
Result (16 Dec): held-out survey points 10.2 mm to the nearest point, 2.2 mm to the plane; snapped returns 7.6 and
0.57 mm. Not as stated (the floor is larger than 7.6 mm, not equal to it), but the cause stands: nearest-point
distance cannot resolve below about 1 cm, the local plane can.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import labs.ch15.accumulate as A
import labs.ch16.surfaces as M
import labs.ch20.obs as O


def to_plane(tree, X, Q, k=16, r=0.10):
    d, i = tree.query(Q, k=k, distance_upper_bound=r, workers=-1); ok = np.isfinite(d).sum(1) >= 6
    w = np.isfinite(d)[..., None]; P = X[np.minimum(np.where(np.isfinite(d), i, i[:, :1]), len(X) - 1)]
    c = (P * w).sum(1) / np.maximum(w.sum(1), 1); Y = (P - c[:, None]) * w; n = np.linalg.eigh(np.einsum("nki,nkj->nij", Y, Y))[1][:, :, 0]
    return np.abs(np.einsum("ij,ij->i", Q - c, n))[ok], d[:, 0][ok]


def main(runs, smoke):
    tag = "smoke" if smoke else "full"; root = Path(runs) / "ch20/obs"; out = root / tag
    ref18 = json.loads((Path(runs) / f"ch18/fusion/{tag}/fusion.json").read_text()); A.init(); M.init(out)
    sqs, cnt, *_ = O.prepare(root, out, smoke, np.random.default_rng(2000), ref18); q0 = max(sqs, key=lambda q: cnt.get(q, 0))
    Gs = O.G["survey"]; lo = np.array(q0) * M.TILE; inq = np.all((Gs[:, :2] >= lo) & (Gs[:, :2] < lo + M.TILE), 1)
    rng = np.random.default_rng(21); held = inq & (rng.random(len(Gs)) < 0.01); rest = Gs[~held]; tr = cKDTree(rest)
    pl, nn = to_plane(tr, rest, Gs[held]); res = dict(held_out=dict(points=int(held.sum()), nearest_mm=1e3 * float(np.median(nn)), plane_mm=1e3 * float(np.median(pl))))
    rows = np.nonzero(O.in_square(q0) & O.G["dedup"])[0]; Q = O.snapped(O.G["P"][rows], O.G["O"][O.G["g"][rows]]); Q = Q[np.isfinite(Q[:, 0])]
    Q = Q[rng.choice(len(Q), min(200_000, len(Q)), replace=False)]; pl2, nn2 = to_plane(O.G["tree"], Gs, Q)
    res["snapped"] = dict(points=int(len(Q)), nearest_mm=1e3 * float(np.median(nn2)), plane_mm=1e3 * float(np.median(pl2)))
    res["holds"] = bool(abs(res["held_out"]["nearest_mm"] - 7.6) <= 2.0 and res["held_out"]["plane_mm"] < 0.5 * res["held_out"]["nearest_mm"])
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
