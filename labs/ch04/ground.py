"""Chapter 4: which returns hide a yaw error from the survey?

    SPIRES_ROOT=<dataset root> python -m labs.ch04.ground CH01_RUN OUT.json [--smoke]

The 20 sweeps and the 2 to 10 m returns of labs/ch04/extrinsic.py, with a yaw error added to the mounting. The survey
lies a median 2.7 cm from the returns at 1 degree although they moved by 7.1 cm. Two groups could cause it: the ground, on
which a turn about the vertical leaves a return, and walls, along which a return is pushed. Each return is put into one
group by the survey, from the plane through the 30 survey points nearest to its CORRECT place: ground if the normal is
within 25 degrees of vertical, wall if it is within 25 degrees of horizontal, other otherwise.

Written before the run
  Y0 the median over all finite distances equals extrinsic.json at 0, 1 and 180 degrees within 1e-6 m
  Decision: a group hides the error if its median distance at 1 degree rises by less than half as much as its median
     displacement across the surface of a wall met at 45 degrees would, 7.1 cm x sin(45 deg) / 2 = 2.5 cm
SMOKE (--smoke): the first two sweeps, and Y0 against the per-sweep medians.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import geom, se3, spires as S
from labs.ch01.build_data import load_tls


def main(run, out, smoke):
    st = json.loads((Path(run) / "stats.json").read_text()); idx = st["S3_sweeps"][:2] if smoke else st["S3_sweeps"]
    ref = json.loads(Path("results/ch04/extrinsic/full/extrinsic.json").read_text())["variants"]
    ts, T = S.tum(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); sw = S.Sweeps("kb04"); angles = (0, 0.25, 1, 2, 180); D = {a: [] for a in angles}; M = {a: [] for a in angles}; kind = []; per = {a: [] for a in angles}
    turn = lambda d: S.T_BASE_LIDAR @ se3.make(se3.exp_so3(np.radians(d) * np.array([0, 0, 1.0])), np.zeros(3))
    for i in idx:                                                              # one sweep's surroundings at a time: memory
        a = sw[i]; a = a[~S.dual_duplicate_mask(a)]; q = {}
        for d in angles:
            z = S.deskew(a, ts, T, T_bl=turn(d)); m = (z["r"] >= 2) & (z["r"] <= 10); q[d] = z["p"][m]
        lo = np.min([v.min(0) for v in q.values()], 0) - 2.0; hi = np.max([v.max(0) for v in q.values()], 0) + 2.0
        G, _, _ = load_tls(lo, hi); tree = cKDTree(G); near = tree.query(q[0], k=30, workers=2)[1]
        Z = G[near]; Z = Z - Z.mean(1, keepdims=True); n = np.linalg.eigh(np.einsum("nki,nkj->nij", Z, Z))[1][:, :, 0]; up = np.abs(n[:, 2])
        kind.append(np.where(up > np.cos(np.radians(25)), 0, np.where(up < np.sin(np.radians(25)), 1, 2)))
        for d in angles:
            e = tree.query(q[d], distance_upper_bound=2.0, workers=2)[0]; D[d].append(e); M[d].append(np.linalg.norm(q[d] - q[0], axis=1)); per[d].append(float(np.median(e[np.isfinite(e)])))
        print(i, len(q[0]), flush=True)
    k = np.concatenate(kind); D = {d: np.concatenate(v) for d, v in D.items()}; M = {d: np.concatenate(v) for d, v in M.items()}; names = ("ground", "wall", "other")
    res = dict(sweeps=idx, returns=len(k), share={n: float((k == j).mean()) for j, n in enumerate(names)}, table={})
    for d in angles:
        res["table"][str(d)] = {n: dict(median_m=float(np.median(D[d][s])) if np.isfinite(np.median(D[d][s])) else None, moved_m=float(np.median(M[d][s])), within_5cm=float((D[d][s] < 0.05).mean()), beyond_2m=float(np.isinf(D[d][s]).mean()))
                                for n, s in [("all", np.ones(len(k), bool))] + [(n, k == j) for j, n in enumerate(names)]}
    fin = {d: float(np.median(v[np.isfinite(v)])) for d, v in D.items()}; key = {0: "V0", 1: "yaw_1", 180: "yaw_180"}
    res["finite_median_m"] = fin
    dev = max(abs(np.array(per[d]) * 100 - np.array(ref[v]["per_sweep_median_finite_cm"][:len(idx)])).max() / 100 for d, v in key.items()) if smoke else max(abs(fin[d] - ref[v]["median_finite_m"]) for d, v in key.items())
    res["Y0"] = dict(max_dev_m=float(dev), PASS=bool(dev < 1e-6)); rise = {n: res["table"]["1"][n]["median_m"] - res["table"]["0"][n]["median_m"] for n in names[:2]}
    res["rise_at_1deg_m"] = rise; res["hides"] = {n: bool(v < 0.025) for n, v in rise.items()}
    low = D[180] <= np.median(D[180]); res["ground_share_of_nearer_half_at_180"] = float((k[low] == 0).mean())
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--smoke" in sys.argv)
