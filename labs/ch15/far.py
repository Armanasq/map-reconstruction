"""Chapter 15, where the map disagrees with the survey: is a far point behind a surface the survey scanned?

    python -m labs.ch15.far RUNS_DIR [--smoke]

Reads RUNS_DIR/ch15/accumulate/full/map_far.npz (map points more than 20 cm from the survey, written by accumulate.py)
and writes RUNS_DIR/ch15/far/{smoke,full}/far.json and crops/*.png. Added after the full map was scored: the groups of
accumulate.py chain together at full scale (the five largest are 10 to 24 m across), so their crops show scenes, not
causes. This is a descriptive measurement, not an acceptance test of the map.

Question, written before running: what share of far points lies behind a surface the survey did scan, as seen from the
walked path? Such a point was measured through an opening (a window, a door, an archway) into space the survey never
scanned, or the surface was closed on the survey's day and open on the walk's.
Method: a random sample of far points (seed 15). The sensor position is approximated by the nearest point of the path,
sampled every 0.5 s. The segment from it to the far point is sampled every 2 cm, from 1 m after the sensor to 0.3 m before
the point. If a sample lies within 3 cm of a survey point, the far point is "behind". Otherwise it is "in front", split
by how many sweeps put a return in its 10 cm voxel: at most 10 ("seen briefly") or more ("seen often").
Checks, written before running:
 K1 (known answer, tests/test_ch15.py) a synthetic surveyed wall at 10 m from the path: a point at 12 m is behind, at 8 m
    in front
 K2 (independent source, the camera images) for six random "behind" points of the smoke sample, the projected point in the
    nearest camera image falls on a window, door, archway or other opening in at least four. Judged by eye, recorded in
    the text with the crops
History. K2 failed on the first smoke run: of the five "behind" points that projected into an image, three fell on
brick. The crops were taken from the nearest path position, the one from which the survey hides the point by
construction. Cause tests (labs/ch15/diag_k2.py): reflecting the points across the facade did not land them on the survey
(median 1.03 m, control 0.69 m), but 95 % of them have a clear line of sight from some other path position within 60 m.
The crop of a "behind" point is now taken from the nearest path position with a clear line of sight, sampled every 2 s.
The classification and K2's criterion are unchanged. Second smoke run: K2 failed again. Of five crops, two fall on window
glass, one on a dark recess and two on brick. The cause is not found, and the full sample was not run.
Redone in labs/ch15/far_returns.py with each raw return's own beam, where K2 passes as written. This
script's failures stay as recorded.
SMOKE (--smoke): 600 sampled points. Full: 200,000.
"""
import json, shutil, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord
import labs.ch15.accumulate as A

STEP, NEAR, START, END_GAP = 0.02, 0.03, 1.0, 0.3


def classify(P, C, survey_tree):
    """For points P seen from sensor positions C, True where the segment C -> P passes within NEAR of the survey."""
    out = np.zeros(len(P), bool)
    for i, (p, c) in enumerate(zip(P, C)):
        v = p - c; L = np.linalg.norm(v)
        s = np.arange(START, L - END_GAP, STEP)
        if len(s):
            d = survey_tree.query(c + s[:, None] * v / L, distance_upper_bound=NEAR)[0]
            out[i] = bool(np.isfinite(d).any())
    return out


def clear_view(p, Q, tree, reach=60.0):
    """Index into Q of the nearest position with a clear line of sight to p (the segment test of classify), or -1."""
    d = np.linalg.norm(Q - p, axis=1)
    for k in np.argsort(d):
        if d[k] > reach:
            break
        if not classify(p[None], Q[k][None], tree)[0]:
            return int(k)
    return -1


def main(runs, smoke):
    runs = Path(runs); out = runs / "ch15/far" / ("smoke" if smoke else "full"); n = 600 if smoke else 200_000
    src = runs / "ch15/accumulate/full/map_far.npz"
    A.init(); TS, TT = A.TS, A.TT
    with RunRecord(out, dict(smoke=smoke, sample=n, step_m=STEP, near_m=NEAR, start_m=START, end_gap_m=END_GAP),
                   [S.tls_path("kb04"), src]) as rec:
        shutil.rmtree(out / "crops", ignore_errors=True)
        z = np.load(src); rng = np.random.default_rng(15); idx = np.sort(rng.choice(len(z["p"]), n, replace=False))
        P = z["p"][idx].astype(np.float64); nsw = z["nsw"][idx]
        tp = np.arange(TS[0], TS[-1], 0.5); path = S.interp(TS, TT, tp)[:, :3, 3]; ok = np.isfinite(path[:, 0]); tp, path = tp[ok], path[ok]
        j = cKDTree(path).query(P)[1]; C = path[j]
        G = xyz(read_pcd(S.tls_path("kb04"))).astype(np.float64); tree = cKDTree(G)
        behind = classify(P, C, tree)
        no_survey = ~np.isfinite(tree.query(P, distance_upper_bound=1.0)[0])
        brief = ~behind & (nsw <= 10); often = ~behind & (nsw > 10)
        res = dict(sample=n, far_points=int(len(z["p"])), behind=float(behind.mean()), front_seen_briefly=float(brief.mean()),
                   front_seen_often=float(often.mean()), no_survey_within_1m=float(no_survey.mean()),
                   behind_no_survey_within_1m=float(no_survey[behind].mean()) if behind.any() else float("nan"),
                   range_from_path_median_m=float(np.median(np.linalg.norm(P - C, axis=1))))
        res["shares_add_up"] = bool(abs(res["behind"] + res["front_seen_briefly"] + res["front_seen_often"] - 1) < 1e-12)
        # crops for six random points of each class, from the camera image nearest the time of the nearest path point
        si = np.searchsorted(A.SW.t, tp[j]).clip(0, len(A.SW.t) - 1); res["crops"] = {}
        for name, m in (("behind", behind), ("brief", brief), ("often", often)):
            pick = rng.choice(np.nonzero(m)[0], min(6, int(m.sum())), replace=False); g = []
            for k, i in enumerate(pick):
                s = si[i]
                if name == "behind":
                    q = clear_view(P[i], path[::4], tree)
                    s = np.searchsorted(A.SW.t, tp[::4][q]).clip(0, len(A.SW.t) - 1) if q >= 0 else s
                g.append(dict(rank=f"{name}{k + 1}", centroid=P[i].tolist(), extent_m=[0.5, 0.5, 0.5], mid_sweep=int(s)))
            res["crops"][name] = A.crops(g, out / "crops", 0.0)
        (out / "far.json").write_text(json.dumps(res, indent=1)); rec.extra["shares_add_up"] = res["shares_add_up"]
    print(json.dumps({k: v for k, v in res.items() if k != "crops"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
