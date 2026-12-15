"""Chapter 15, cause test for the failed check K2 of far.py: are the "behind" points mirror images in window glass?

    python -m labs.ch15.diag_k2 RUNS_DIR

K2 failed on the smoke sample: of the five "behind" points that projected into a camera image, three fell on brick, not
on an opening. One candidate cause is reflection. A beam that meets glass and is reflected to an object o returns a
range that places the point at the mirror image of o behind the glass plane. If so, reflecting the point back across
the facade plane should land it on a real surface.
Test, written before running: for each "behind" point of the smoke sample (same seed and sample as far.py), take the
first segment sample within 3 cm of the survey as the crossing x, fit a plane to the survey points within 15 cm of x
(at least 20 points), and reflect the point across it. Control: the same reflected point rotated by 30 deg about the
vertical through x, either way (same depth and height, another direction). Reflection is supported if the median
distance from the reflected points to the survey is below 0.3 m and below half the control's median. Otherwise it is
not, and the cause of K2 stays open.
Result: not supported (reflected median 1.03 m, control 0.69 m).
Second test, written after the first and before running: the "behind" class uses only the nearest point of the path as
the sensor position, and the camera image is taken from there too, so a point the LiDAR saw through an opening from
elsewhere on the path would show brick in that image. For each "behind" point, test every path position within 60 m,
sampled every 2 s, with the same segment test. The viewpoint explanation is supported if at least 80 % of "behind"
points have a clear line of sight from at least one path position. Points with none cannot have been measured directly
from the walk: the survey holds a surface between them and the whole path (a door or a window closed or covered on the
survey's day, an object moved), or the return is not a direct one.
Writes RUNS_DIR/ch15/far/diag_k2.json.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz
import labs.ch15.accumulate as A
from labs.ch15.far import STEP, NEAR, START, END_GAP


def crossing(p, c, tree):
    v = p - c; L = np.linalg.norm(v); s = np.arange(START, L - END_GAP, STEP); q = c + s[:, None] * v / L
    d = tree.query(q, distance_upper_bound=NEAR)[0]; k = np.nonzero(np.isfinite(d))[0]
    return q[k[0]] if len(k) else None


def rot_z(p, x, a):
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); return x + (p - x) @ R.T


def main(runs):
    runs = Path(runs); A.init(); TS, TT = A.TS, A.TT
    z = np.load(runs / "ch15/accumulate/full/map_far.npz"); rng = np.random.default_rng(15); idx = np.sort(rng.choice(len(z["p"]), 600, replace=False))
    P = z["p"][idx].astype(np.float64)
    tp = np.arange(TS[0], TS[-1], 0.5); path = S.interp(TS, TT, tp)[:, :3, 3]; path = path[np.isfinite(path[:, 0])]
    C = path[cKDTree(path).query(P)[1]]
    G = xyz(read_pcd(S.tls_path("kb04"))).astype(np.float64); tree = cKDTree(G)
    refl, ctrl, skipped = [], [], 0
    for p, c in zip(P, C):
        x = crossing(p, c, tree)
        if x is None:
            continue
        nb = G[tree.query_ball_point(x, 0.15)]
        if len(nb) < 20:
            skipped += 1; continue
        m = nb.mean(0); n = np.linalg.svd(nb - m)[2][2]
        r = p - 2 * ((p - m) @ n) * n
        refl.append(tree.query(r)[0]); ctrl.append(min(tree.query(rot_z(r, x, np.radians(a)))[0] for a in (30, -30)))
    refl, ctrl = np.array(refl), np.array(ctrl)
    from labs.ch15.far import classify
    behind = classify(P, C, tree); Q = path[::4]; clear = []
    for p in P[behind]:
        V = Q[np.linalg.norm(Q - p, axis=1) <= 60]
        clear.append(bool((~classify(np.repeat(p[None], len(V), 0), V, tree)).any()) if len(V) else False)
    clear = np.array(clear)
    res = dict(behind_tested=len(refl), skipped_sparse_plane=skipped, reflected_median_m=float(np.median(refl)),
               control_median_m=float(np.median(ctrl)), reflected_within_0_1m=float((refl < 0.1).mean()), control_within_0_1m=float((ctrl < 0.1).mean()))
    res.update(behind_for_viewpoints=int(len(clear)), clear_from_some_path_position=float(clear.mean()))
    res["viewpoint_supported"] = bool(res["clear_from_some_path_position"] >= 0.8)
    res["reflection_supported"] = bool(res["reflected_median_m"] < 0.3 and res["reflected_median_m"] < 0.5 * res["control_median_m"])
    (runs / "ch15/far/diag_k2.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
