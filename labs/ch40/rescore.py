"""Chapter 40: what else the finished maps of the two whole walks say. Nothing is built again.

    python -W error -m labs.ch40.rescore OUT_DIR kb04 RUN_DIR      # RUN_DIR: the folder labs.ch40.system filled for this walk
    python -W error -m labs.ch40.rescore OUT_DIR oq01 RUN_DIR
    python -W error -m labs.ch40.rescore OUT_DIR judge             # the choice of a setting, from the two files above

For every site: the differences between the maps with their standard error from ground squares of 10, 20 and 40 m, loops closed against
odometry included; precision and recall of the point maps when a voxel must hold at least k returns; how much of the survey a map of one
point per 10 cm voxel can reach at all; what the points are that lie off the survey.
Checks, written before the run:
  R1 (known answer) precision and recall of the four maps equal those in RUN_DIR/result.json within 1e-9
  R2 (known answer) the standard errors with squares of 40 m equal those stored there within 1e-9. (First judged with 10 m, the squares
     of version 1 of recon3d/pipeline.py, against the records of that version. Version 2 stores 40 m)
  R3 (known answer) the survey reduced to one mean per voxel has a recall of at least 0.999 at 10 cm. In a voxel of 10 cm a point is at
     most 17 cm from the mean, so this holds for surfaces and not by construction; below it the ceiling at 5 cm would mean nothing
The choice, fixed before Observatory Quarter was scored with any k but 1 (the precisions of Keble for k up to 10 were known from a review):
  k is chosen from 1, 2, 3, 5, 10 at Keble: the largest F-score at 10 cm (harmonic mean of precision and recall) of the map with loops closed.
  It is right for the second site if there its F-score is higher than that of k = 1 by more than two standard errors of the paired
  difference (squares of 40 m). Prediction: it is.
The use, fixed at the same time: a site plan at 1:500. A line 0.2 mm wide covers 10 cm there. Required: 95 % of the map's points within
  10 cm of the survey, and 80 % of the survey within 15 m of the path found within 10 cm, each by more than two standard errors.
  Some k may be used, but the same at both sites. Prediction: no k meets both, and with the reference poses none does either.
"""
import json, sys
from pathlib import Path

import numpy as np

from recon3d import pipeline as L, spires as SP
from recon3d.accumulate import accumulate
from recon3d.metrics import block_key, paired_boot

def redraw(keys, values):
    """paired_boot, or NaN when fewer than 10 squares are left, as in recon3d.pipeline.score: a draw of a few squares can miss a map entirely."""
    return paired_boot(keys, values) if min(len(np.unique(k)) for k in keys) >= 10 else [np.full(2, np.nan)] * len(keys)


KS, SIDES, TAUS = (1, 2, 3, 5, 10), (10.0, 20.0, 40.0), (0.05, 0.1)


def site(out, q, run):
    run, stored = Path(run), json.loads((Path(run) / "result.json").read_text()); load = lambda n: dict(np.load(run / f"{n}.npz")); e, m = load("errors"), load("surface")
    ref, o, c = load("points_reference"), load("points_open"), load("points"); t = load("track")["t"]
    maps = {"reference poses": ref["P"], "odometry": L.transform(e["A"], o["P"]), "loops closed": L.transform(e["B"], c["P"]), "mesh": L.transform(e["B"], L.sample(m["V"], m["F"]))}
    count = {"reference poses": ref["count"], "odometry": o["count"], "loops closed": c["count"]}; del m, ref, o, c
    G = SP.interp(*SP.tum(SP.seq_dir(q) / "processed/trajectory/gt-tum.txt"), t); way = G[np.isfinite(G[:, 0, 0])][:, :3, 3]
    lo = np.min([P.min(0) for P in maps.values()] + [way.min(0) - 15], axis=0)[:2] - 1; hi = np.max([P.max(0) for P in maps.values()] + [way.max(0) + 15], axis=0)[:2] + 1
    S = L.survey_near(SP.tls_path(q), lo, hi); box = np.all((S[:, :2] > way.min(0)[:2] - 15) & (S[:, :2] < way.max(0)[:2] + 15), axis=1); S_box = S[box]
    near = L.one_per_voxel(S_box, 0.1); near = near[L.cKDTree(way).query(near, distance_upper_bound=15.0, workers=4)[0] < 15.0]; print(q, "survey", len(S), "near the path", len(near), flush=True)
    own = accumulate((S_box[i : i + 5_000_000].astype(float) for i in range(0, len(S_box), 5_000_000)), 0.1).means(); f = L.nearest([near], own)[0]; ceiling = {str(x): float(np.mean(f < x)) for x in TAUS}; del own, S_box
    D = dict(zip(maps, L.nearest(list(maps.values()), S))); F = {n: L.nearest([near], P)[0] for n, P in maps.items()}; del S; print("distances", flush=True)
    key = {s: ({n: block_key(P, s) for n, P in maps.items()}, block_key(near, s)) for s in SIDES}
    hit = lambda n, what, x: (D[n] < x) if what == "precision" else (F[n] < x); at = lambda n, what, s: key[s][0][n] if what == "precision" else key[s][1]
    pairs, r = [("odometry", "reference poses"), ("loops closed", "reference poses"), ("mesh", "reference poses"), ("loops closed", "odometry")], {}
    r["maps"] = {n: {f"{w} {x}": float(np.mean(hit(n, w, x))) for w in ("precision", "recall") for x in TAUS} for n in maps}; r["squares"] = {str(int(s)): len(np.unique(key[s][0]["loops closed"])) for s in SIDES}; r["differences"] = {}
    for a, b in pairs:
        d = r["differences"][f"{a} - {b}"] = {}
        for w in ("precision", "recall"):
            for x in TAUS:
                u, v = hit(a, w, x), hit(b, w, x); se = {}
                for s in SIDES:
                    B, A = redraw([at(b, w, s), at(a, w, s)], [v, u]); se[str(int(s))] = float(np.std(A - B))
                d[f"{w} {x}"] = dict(change=float(np.mean(u) - np.mean(v)), se=se)
    r["ceiling_recall"] = ceiling; r["off_survey"] = {n: dict(share=float(np.mean(D[n] >= 0.1)), of_these_single=float(np.mean(k[D[n] >= 0.1] == 1)), of_these_beyond_50cm=float(np.mean(D[n][D[n] >= 0.1] >= 0.5)), single=float(np.mean(k == 1))) for n, k in count.items()}
    r["least_count"] = {}
    for n in count:
        T = r["least_count"][n] = {}; draws = {}
        for k in KS:
            keep = count[n] >= k; g = F[n] if k == 1 else L.nearest([near], maps[n][keep])[0]; row = dict(kept=float(np.mean(keep)))
            for x in TAUS:
                row[f"precision {x}"], row[f"recall {x}"] = float(np.mean(D[n][keep] < x)), float(np.mean(g < x))
            draws[k] = key[40.0][0][n][keep], D[n][keep] < 0.1, g < 0.1; T[str(k)] = row
        ok = [k for k in KS if len(np.unique(draws[k][0])) >= 10]             # a strict k leaves a map of few squares: no standard error for that k alone
        boot = redraw([a for k in ok for a in (draws[k][0], key[40.0][1])], [a for k in ok for a in draws[k][1:]]); f = lambda p, q: 2 * p * q / (p + q); F1 = {k: f(boot[2 * i], boot[2 * i + 1]) for i, k in enumerate(ok)}
        for k in KS:
            row = T[str(k)]; row["F 0.1"] = f(row["precision 0.1"], row["recall 0.1"]); P, R, d = (boot[2 * ok.index(k)], boot[2 * ok.index(k) + 1], F1[k] - F1[1]) if k in ok else [np.full(2, np.nan)] * 3
            row["se precision 0.1"], row["se recall 0.1"], row["se of F - F(1)"] = float(np.std(P)), float(np.std(R)), float(np.std(d))
    was = stored["maps"]; r["R1"] = bool(max(abs(r["maps"][n][m] - was[n][m]) for n in maps for m in r["maps"][n]) < 1e-9)
    r["R2"] = bool(max(abs(r["differences"][f"{n} - reference poses"][m]["se"]["40"] - was[n][f"se of {m}"]) for n in list(maps)[1:] for m in r["maps"][n]) < 1e-9); r["R3"] = ceiling["0.1"] >= 0.999
    (Path(out) / f"{q}-maps.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))


def judge(out):
    a, b = (json.loads((Path(out) / f"{q}-maps.json").read_text())["least_count"] for q in ("kb04", "oq01")); n = "loops closed"
    k = max(a[n], key=lambda k: a[n][k]["F 0.1"]); gain, se = b[n][k]["F 0.1"] - b[n]["1"]["F 0.1"], b[n][k]["se of F - F(1)"]
    fit = lambda row: row["precision 0.1"] - 2 * row["se precision 0.1"] > 0.95 and row["recall 0.1"] - 2 * row["se recall 0.1"] > 0.80
    use = {m: [k for k in a[m] if fit(a[m][k]) and fit(b[m][k])] for m in (n, "reference poses")}
    r = dict(chosen=int(k), gain=gain, se=se, right_at_second_site=bool(k != "1" and gain > 2 * se), site_plan_met_with=use); (Path(out) / "tuning.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))


if __name__ == "__main__":
    Path(sys.argv[1]).mkdir(parents=True, exist_ok=True); judge(sys.argv[1]) if sys.argv[2] == "judge" else site(*sys.argv[1:4])
