"""Chapter 40: how the quantities behind the limits of recon3d/pipeline.py spread when nothing is wrong.

    python -W error -m labs.ch40.limits OUT.json [--smoke]

A  check_sensors on made-up walks whose turning is scaled down (a correct mounting, a correct clock; 4 seeds each) and on 12 stretches
   of 5 s from each real walk. Kept: RMS turn rate about the second most used axis (deg/s), the angle and the delay it reports.
B  the share of a sweep that lies on the sweep a second later (`agreement`), at 40 places of each walk, with the stored poses.
C  the largest residual and the smallest overlap of any registration of the two stored walks.
D  the turn rate about the second axis over every stretch of 5 s of both walks, starting at every 25th sweep: the quietest one.
Checks, written before the run:
  N1 (known answer) on the made-up walks with full turning the angle is below 2 degrees and the delay below 5 ms: the truth is 0 and 0
  N2 (second code) the median of B at every second place differs from check_poses(places=20) by less than 0.05
Rule for least_turn, written before the run: the smallest whole number of deg/s above which every made-up walk and every real stretch
reports an angle below 5 degrees, half of what check_sensors allows. If a real stretch above 10 deg/s reports more, there is no such number.
What came out, and what was decided after it: the rule gives 1 deg/s. That number rests on the made-up walks, because no real stretch turns
by less than 5.0 deg/s. But the product of angle and rate is about ten times larger on the real stretches (median 11 deg^2/s) than on the
made-up ones, so at 1 deg/s a real check would be wrong by about 11 degrees and accuse a correct mounting. The limit in the code is 3 deg/s:
stricter than the rule, about 4 degrees of noise, and below everything the two walks contain. D was added for this.
The smoke run failed N2 at Observatory Quarter (0.437 from 6 places against 0.510 from 20). With the same 20 places the two agree exactly, and
9 % of random draws of 6 of the 40 places have a median that far off, so the small sample was the cause. The criterion is unchanged.
"""
import json, sys
from pathlib import Path

import numpy as np

from recon3d import pipeline as L, spires as SP
from recon3d.inertial import made_up_walk, preintegrate, steps
from scipy.spatial.transform import Rotation
from tests.test_pipeline import MadeUp


def second(sweeps, imu):
    t = [float(np.median(b)) for _, b in sweeps]; w = np.array([Rotation.from_matrix(preintegrate(*steps(*imu, a, b)[1:]).R).as_rotvec() / (b - a) for a, b in zip(t, t[1:])])
    return float(np.degrees(np.linalg.svd(w, compute_uv=False)[1] / np.sqrt(len(w))))


def judged(sweeps, imu):
    a, late = L.check_sensors(sweeps, imu, L.T_IMU_LIDAR, most_angle=1e9, most_late=1e9, least_turn=0); return dict(second=second(sweeps, imu), angle=float(a), late_ms=1000 * late)


def main(file, smoke):
    made, real, share, fits, quiet = [], [], {}, {}, {}
    for sway in (1.0, 0.0) if smoke else (1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.0):
        for seed in range(1 if smoke else 4):
            w = MadeUp(); w.imu, w.truth = made_up_walk(5.0, seed=seed, sway=sway); made.append(dict(sway=sway, seed=seed) | judged([L.read_sweep(w[k]) for k in range(50)], w.imu))
    for q in ("kb04", "oq01"):
        sw, imu, z = SP.Sweeps(q), SP.imu(q), np.load(f"results/ch40/system/{q}/track.npz")
        for k in np.linspace(1, len(sw) - 60, 2 if smoke else 12).astype(int):
            try:
                real.append(dict(walk=q, sweep=int(k)) | judged([L.read_sweep(sw[i]) for i in range(k, k + 50)], imu))
            except ValueError as why:                                       # the LiDAR alone lost the way
                real.append(dict(walk=q, sweep=int(k), failed=str(why)))
        p = L.Placed(sw, imu, z["t"], z["X"]); n = 6 if smoke else 40; a = [L.agreement(p, i + 10, i) for i in np.linspace(0, len(p) - 11, n).astype(int)]
        share[q] = dict(median=float(np.median(a)), p10=float(np.percentile(a, 10)), p90=float(np.percentile(a, 90)), least=min(a), most=max(a), check_poses=L.check_poses(p))
        e = z["evidence"]; fits[q] = dict(largest_rms=float(np.nanmax(e[:, 0])), least_overlap=float(np.nanmin(e[:, 1])), sweeps=len(e))
        mid = sw.t + 0.05; quiet[q] = min(second([(None, mid[i : i + 1]) for i in range(k, k + 50)], imu) for k in range(1, len(sw) - 60, 1000 if smoke else 25))
    full = [m for m in made if m["sway"] == 1]; rows = made + [r for r in real if "angle" in r]
    bad = max([r["second"] for r in rows if r["angle"] >= 5], default=0.0)
    out = dict(made_up=made, real=real, agreement=share, fits=fits, quietest=quiet, noise={n: float(np.median([r["angle"] * r["second"] for r in x if "angle" in r and r["second"] > 1])) for n, x in (("made_up", made), ("real", real))}, least_turn=int(np.floor(bad)) + 1 if bad < 10 else None,
               N1=all(m["angle"] < 2 and abs(m["late_ms"]) < 5 for m in full), N2=all(abs(s["median"] - s["check_poses"]) < 0.05 for s in share.values()))
    Path(file).parent.mkdir(parents=True, exist_ok=True); Path(file).write_text(json.dumps(out, indent=1))
    for r in made + real:
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})
    print(json.dumps({k: v for k, v in out.items() if k not in ("made_up", "real")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
