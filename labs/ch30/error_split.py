"""Chapter 30.5: what the ATE of the LiDAR-inertial walk consists of, before and after loop closure.

    python -W error -m labs.ch30.error_split OUT_JSON

Reads the two recorded trajectories and Chapter 28's LiDAR-only one, aligns each to the reference by one rigid motion (as the ATE does), and reports the root mean square, the median, the
90th percentile and the largest error, and the root mean square along each axis of the reference (z is up).
Known answer, written before the run: the root mean square equals the ATE recorded by loops.py to 1 mm, and the squares of the three
axes add up to its square. The reference only scores.
"""
import json, sys
from pathlib import Path

import numpy as np

from recon3d import spires as SP
from recon3d.register import kabsch, transform


def split(path, ref):
    t, T = SP.tum(path); R = SP.interp(*ref, t); ok = np.isfinite(R[:, 0, 0]); P, Q = T[ok, :3, 3], R[ok, :3, 3]
    E = transform(kabsch(P, Q), P) - Q; e = np.linalg.norm(E, axis=1); x, y, z = np.sqrt((E ** 2).mean(0))
    return dict(poses=int(ok.sum()), ate_m=float(np.sqrt((e ** 2).mean())), median_m=float(np.median(e)), p90_m=float(np.percentile(e, 90)), max_m=float(e.max()),
                x_m=float(x), y_m=float(y), z_m=float(z), horizontal_m=float(np.hypot(x, y)))


def main(out):
    ref = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); old = json.loads(Path("results/ch30/full/lio/loops.json").read_text())
    r = dict(odometry=split("results/ch29/full/lio-tum.txt", ref), loops_closed=split("results/ch30/full/lio/gnc-tum.txt", ref),
             lidar_only=split("results/ch28/full/cv-tum.txt", ref))
    r["recorded_ate_m"] = [old["scores"]["odometry"]["ate_m"], old["scores"]["gnc"]["ate_m"]]
    r["known_answer"] = bool(all(abs(r[k]["ate_m"] - q) < 1e-3 for k, q in zip(("odometry", "loops_closed"), r["recorded_ate_m"]))
                             and all(abs(np.hypot(v["horizontal_m"], v["z_m"]) - v["ate_m"]) < 1e-9 for v in (r["odometry"], r["loops_closed"])))
    Path(out).write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
