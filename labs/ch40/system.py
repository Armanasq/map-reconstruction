"""Chapter 40: the reader's system, recon3d/pipeline.py, judged on both sites.

    python -W error -m labs.ch40.system OUT_DIR kb04 --smoke      # 20 s from 255 s on, where LiDAR alone got lost
    python -W error -m labs.ch40.system OUT_DIR kb04 --loops      # two stretches past the same place: loop closure on real sweeps
    python -W error -m labs.ch40.system OUT_DIR kb04              # the whole walk
    python -W error -m labs.ch40.system OUT_DIR oq01              # the second site, the same settings

The run itself is `recon3d.pipeline.run` with its default settings. This file only adds the checks.

Checks, written before the first run:
 Y1 (accounting) every sweep offered ends as a pose or as a refused sweep, except a first one that begins before the IMU
 Y2 (accounting, second reader) the returns in the point map are as many as labs/ch28/odom.py reads from the same sweeps, less
    those outside the first and last pose, where the trajectory gives them no pose: at most one sweep's worth
 Y3 (known answer) a cloud cut out of the survey scores precision 1 and recall 1; the same cloud 2 m higher than the highest
    survey point scores 0
 Y4 (second code) the ATE equals that of labs/ch28/odom.py (its own alignment) within 1e-6 m
 Y5 smoke: ATE of the odometry below 3 cm, Chapter 29's page having reached 1.0 cm on these sweeps.
    Whole walk: the tracker does not get lost, and the map from the reference poses has the lab's precision and recall at 10 cm
    (results/ch40/capstone: Keble 0.652 and 0.842, Observatory Quarter 0.740 and 0.750) within 0.05
 Y6 closing loops does not raise the ATE by more than 1 cm
 YL --loops: the poses are Chapter 29's stored run (results/ch29/full/lio-tum.txt), 200 sweeps of each stretch. At least 3 loops
    are verified, none is switched off, and the ATE of these poses does not rise by more than 1 cm
Predictions for the whole walks, not checks: the odometry's ATE is below the lab's (Keble 0.353 m, Observatory Quarter 1.418 m);
after loop closure it is below the lab's 0.125 and 0.157 m; the final map loses less than 0.1 of precision at 10 cm against the
map from the reference poses, which the lab's pipeline had missed with 0.153 and 0.189.
Can the runs answer this? The lab's losses are 0.08 to 0.42; the standard error of a paired difference of precision over 10 m
squares is a few thousandths on a whole walk (Chapter 13). A difference of 0.02 would be seen.
"""
import argparse, json
from pathlib import Path

import numpy as np

from labs.ch28 import odom as O
from recon3d import pipeline as L, spires as SP
from recon3d.pcd import read_pcd, xyz

LAB = dict(kb04=(0.652, 0.842), oq01=(0.740, 0.750))


def checks(out, s, r, smoke):
    a, b, c = (dict(np.load(out / f"{n}.npz")) for n in ("track", "loops", "points")); sw = SP.Sweeps(s.sequence)
    ref = SP.tum(SP.seq_dir(s.sequence) / "processed/trajectory/gt-tum.txt"); y = {}
    skipped = r["offered"] - r["poses"] - r["refused"]
    y["Y1"] = dict(offered=r["offered"], poses=r["poses"], refused=r["refused"], skipped=skipped, PASS=skipped in ((0, 1) if s.first == 0 else (0,)))
    number = np.searchsorted(sw.t, a["t"], "right") - 1
    n = [len(O.sweep_points(sw[number[i]])[0]) for i in range(0, len(a["t"]), s.every)]
    y["Y2"] = dict(second_reader=int(sum(n)), in_map=int(c["count"].sum()), PASS=bool(0 <= sum(n) - c["count"].sum() <= max(n)))
    survey = xyz(read_pcd(SP.tls_path(s.sequence))[::50]).astype(np.float32); way = SP.interp(*ref, a["t"]); way = way[np.isfinite(way[:, 0, 0])][:, :3, 3]
    q = L.score({"itself": survey, "above": survey + np.float32([0, 0, np.ptp(survey[:, 2]) + 2])}, way, survey); q = {k: {m: v for m, v in d.items() if " of " not in m} for k, d in q.items()}
    y["Y3"] = dict(**q, PASS=bool(min(q["itself"].values()) == 1 and max(q["above"].values()) == 0))
    second = O.score(a["t"], a["X"], ref)["ate_m"], O.score(a["t"], b["X"], ref)["ate_m"]; mine = r["ate_m"]["odometry"], r["ate_m"]["loops closed"]
    y["Y4"] = dict(second_code=second, system=mine, PASS=bool(np.abs(np.subtract(second, mine)).max() < 1e-6))
    if smoke:
        y["Y5"] = dict(ate_m=mine[0], PASS=bool(mine[0] < 0.03))
    else:
        m = r["maps"]["reference poses"]; got = m["precision 0.1"], m["recall 0.1"]
        y["Y5"] = dict(lost=r["lost"], got=got, lab=LAB[s.sequence], PASS=bool(not r["lost"] and np.abs(np.subtract(got, LAB[s.sequence])).max() <= 0.05))
    y["Y6"] = dict(change_m=mine[1] - mine[0], PASS=bool(mine[1] - mine[0] <= 0.01))
    return y


def two_stretches(out):
    """close_loops() on 40 s of real sweeps, the two stretches of 20 s that run closest to each other at least 80 s apart."""
    sw, imu = SP.Sweeps("kb04"), SP.imu("kb04"); t, X = SP.tum("results/ch29/full/lio-tum.txt"); p = X[:, :3, 3]
    far = lambda a, b: min(np.linalg.norm(p[a : a + 200 : 20] - q, axis=1).max() for q in (p[b : b + 200 : 20], p[b : b + 200 : 20][::-1]))
    d, a, b = min((far(a, b), a, b) for a in range(0, len(t) - 200, 50) for b in range(a + 800, len(t) - 200, 50))
    k = np.r_[a : a + 200, b : b + 200]; t, X = t[k], X[k]; placed = L.Placed(sw, imu, t, X); agree = L.check_poses(placed); z = L.close_loops(L.Settings(), placed)
    ref = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); ate = [float(np.sqrt(np.nanmean(L.against_reference(t, Y, ref)[1] ** 2))) for Y in (X, z["X"])]
    y = dict(first=int(a), second=int(b), apart_m=float(d), agree=agree, candidates=len(z["shares"]), verified=len(z["ends"]), least_weight=float(z["weights"].min(initial=1)), ate_m=ate)
    y["PASS"] = bool(len(z["ends"]) >= 3 and y["least_weight"] > 0 and ate[1] < ate[0] + 0.01); out.mkdir(parents=True, exist_ok=True)
    (out / "loops.json").write_text(json.dumps(y, indent=1)); print(json.dumps(y, indent=1))


def main():
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("sequence"); p.add_argument("--smoke", action="store_true"); p.add_argument("--loops", action="store_true"); p = p.parse_args()
    if p.loops:
        return two_stretches(Path(p.out) / "kb04" / "loops")
    s = L.Settings(sequence=p.sequence, **(dict(first=2550 if p.sequence == "kb04" else 1000, count=200) if p.smoke else {}))
    out = Path(p.out) / p.sequence / ("smoke" if p.smoke else "full"); r = L.run(out, s, lambda *x: print(*x, flush=True))
    y = checks(out, s, r, p.smoke); y["PASS"] = all(v["PASS"] for v in y.values())
    (out / "checks.json").write_text(json.dumps(y, indent=1)); print(json.dumps(r, indent=1)); print(json.dumps(y, indent=1))


if __name__ == "__main__":
    main()
