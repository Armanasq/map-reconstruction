"""Chapter 39: what the merge does to the precision of the map.

    python -W error -m labs.ch39.precision PLACEMENT_DIR OUT_DIR [--smoke]

PLACEMENT_DIR is the output of placement.py: the voxels of every walk and the transforms of the merge. The survey and the
reference trajectories are read to evaluate only.
Recall cannot fall when a walk is added, even if that walk is misplaced and doubles every wall. Precision can. Here it is the
share of the map's 5 cm voxels whose centre lies within 10, 20 or 30 cm of the survey, thinned to one point per 10 cm voxel as for
the recall. (With a survey on the map's own 5 cm grid many distances would be exactly 10 cm, and rounding would decide.)
It counts everything that was not surveyed as wrong, such as people, leaves and the street outside, so it is also given
for the voxels within 0.5 m of the survey alone. Maps: each walk as merged, the four merged, and the four merged with every
walk placed by its reference trajectory in place of the registration.
Can the data answer this? The standard error of a paired difference of precision over squares of 10 m is a few thousandths on a
whole walk (Chapter 13). Between walks that covered different ground it will be larger, perhaps 0.01, which still finds a
difference of 0.03. The error of every difference is computed here in the same way (paired bootstrap, 2,000 draws).
Checks, written before the first run:
 V1 (hand calculation) a wall in its place has precision 1, the same wall with a second copy 15 cm beside it 0.5, at 10 cm;
    the recall of both is 1
 V2 (record) the merged map has the number of voxels in site.json, exactly, and the survey the number of points that the
    record's count of missed points and its recall give
 V3 (second way) for 300 voxels the distance equals the one found by comparing with every survey point, within 1e-6 m
Expected, written before the first run:
 E1 at 10 cm the merged map is less precise than its walks on average (each weighted by its voxels): a surface that two walks
    place correctly fills the same voxels, wrong ones fill different voxels
 E2 the merged map is less precise than walk 05 alone, by less than 0.05
 E3 placed by the reference, the merged map is more precise by 0 to 0.05
Peak memory below 4 GB with WORKERS=2. --smoke for the walks with every 10th cloud.
"""
import json, os, sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from labs.ch39 import site as C
from recon3d.runrec import RunRecord

TAUS, NEAR, SIDE = (0.1, 0.2, 0.3), 0.5, 10.0


def nearest(p, ref, reach=NEAR, step=10.0):
    """Distance from each p to the nearest point of ref, infinite beyond reach; in slabs of x, to need less memory."""
    out, slab = np.full(len(p), np.inf), np.floor(p[:, 0] / step)
    for u in np.unique(slab):
        s, m = slab == u, (ref[:, 0] > u * step - reach) & (ref[:, 0] < (u + 1) * step + reach)
        if m.any():
            out[s] = cKDTree(ref[m]).query(p[s], distance_upper_bound=reach, workers=C.W)[0]
    return out


def squares(p, d):
    """Per square of 10 m: voxels, voxels within 0.5 m of the survey, voxels within each distance."""
    k = np.floor(p[:, :2] / SIDE).astype(np.int64); u, i = np.unique(k[:, 0] * 100_000 + k[:, 1], return_inverse=True)
    return u, np.stack([np.bincount(i, w, len(u)) for w in (None, (d < NEAR) * 1., *((d < t) * 1. for t in TAUS))], 1)


def main(run, out, smoke):
    run, out = Path(run), Path(out); out.mkdir(parents=True, exist_ok=True); place = json.loads((run / "placement.json").read_text())
    cfg = dict(smoke=smoke, taus=TAUS, near=NEAR, square_m=SIDE, draws=2000); assert place["config"]["smoke"] == smoke
    with RunRecord(out, cfg, [run / "placement.json", *(run / f"voxels_{k}.npy" for k in C.KEYS)]):
        res = dict(config=cfg); g = np.random.default_rng(39)
        y, z = np.meshgrid(np.arange(200), np.arange(80)); wall = (np.stack([0 * y, y, z], -1).reshape(-1, 3) + .5) * .05; two = np.r_[wall, wall + [.15, 0, 0]]; flat = np.unique(np.floor(wall / .1), axis=0) * .1 + .05
        v = [float((nearest(a, b) < .1).mean()) for a, b in ((wall, flat), (two, flat), (flat, wall), (flat, two))]
        res["V1"] = dict(precision=v[:2], recall=v[2:], PASS=v == [1, .5, 1, 1]); C.log("V1", res["V1"])
        A = {k: C.ref_frame(k)[0] for k in C.KEYS}; inv = np.linalg.inv; G = C.survey_10cm(inv(A[C.HUB])); C.log("survey", len(G)); res["survey_points"] = len(G)
        S, res["maps"] = {}, {}; moved = {}
        def score(name, keys):
            p = C.centres(keys); d = nearest(p, G); S[name] = squares(p, d); n = S[name][1].sum(0)
            res["maps"][name] = dict(voxels=len(keys), near_survey=n[1] / n[0], precision={str(t): x / n[0] for t, x in zip(TAUS, n[2:])}, precision_near_survey={str(t): x / n[1] for t, x in zip(TAUS, n[2:])}); C.log(name, res["maps"][name])
            return p, d
        load = lambda k, T: C.transform_keys(np.load(run / f"voxels_{k}.npy"), T)
        for k in C.KEYS:
            moved[k] = load(k, np.array(place["merge"][k])); score(k, moved[k])
        p, d = score("merged", np.unique(np.concatenate([moved.pop(k) for k in C.KEYS])))
        i = g.choice(len(p), 300, replace=False); brute = np.array([np.sqrt(min(((G[a:a + 1_000_000] - q) ** 2).sum(1).min() for a in range(0, len(G), 1_000_000))) for q in p[i]])
        res["V3"] = dict(largest_difference_m=float(np.abs(np.where(brute < NEAR, brute, 0) - np.where(np.isfinite(d[i]), d[i], 0)).max())); res["V3"]["PASS"] = res["V3"]["largest_difference_m"] < 1e-6; del p, d
        site = json.loads((run.parents[1] / "all_clouds" / run.name / "site.json").read_text())["memory"]["voxels"]; n = round(place["missed"]["at_10cm"]["points"] / (1 - place["recall"]["merged"]["0.1"])); res["V2"] = dict(voxels=res["maps"]["merged"]["voxels"], record=site, survey=len(G), survey_record=n, PASS=res["maps"]["merged"]["voxels"] == site and len(G) == n)
        score("merged by the reference", np.unique(np.concatenate([load(k, inv(A[C.HUB]) @ A[k]) for k in C.KEYS])))
        # differences, over the same draws of squares
        u = np.unique(np.concatenate([s[0] for s in S.values()])); full = {}
        for n, (k, c) in S.items():
            full[n] = np.zeros((len(u), c.shape[1])); full[n][np.searchsorted(u, k)] = c
        full["walks on average"] = sum(full[k] for k in C.KEYS); W = g.multinomial(len(u), np.full(len(u), 1 / len(u)), cfg["draws"]); res["squares"], res["differences"] = len(u), {}
        for a, b in (("merged", "kb05"), ("merged", "walks on average"), ("merged by the reference", "merged")):
            r = res["differences"][f"{a} - {b}"] = {}
            for i, t in enumerate(TAUS):
                for name, base in (("precision", 0), ("precision_near_survey", 1)):
                    f = lambda w, n: (w @ full[n][:, 2 + i]) / (w @ full[n][:, base]); one = np.ones(len(u))
                    r[f"{name} {t}"] = dict(value=float(f(one, a) - f(one, b)), se=float(np.std(f(W, a) - f(W, b))))
        res["maps"]["walks on average"] = dict(precision={str(t): float(full["walks on average"][:, 2 + i].sum() / full["walks on average"][:, 0].sum()) for i, t in enumerate(TAUS)})
        q = {k: v["precision 0.1"]["value"] for k, v in res["differences"].items()}
        res["expected"] = dict(E1=q["merged - walks on average"] < 0, E2=-.05 < q["merged - kb05"] < 0, E3=0 <= q["merged by the reference - merged"] <= .05)
        res["PASS"] = bool(res["V1"]["PASS"] and res["V2"]["PASS"] and res["V3"]["PASS"])
        (out / "precision.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--smoke" in sys.argv)
