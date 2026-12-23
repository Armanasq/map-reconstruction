"""What repairs the odometry at 267 s: the gyroscope's turn, or registering each sweep once instead of twice?

The hands-on page changed both at once. Here all four combinations run over the same 200 sweeps from 255 s.
Written before the run:
  K1  known answer: the two combinations of the page come out as printed there, 2.1 m off at the end without the gyroscope and
      two passes, 0.10 m with it and one pass (to the digits printed)
  rule: the gyroscope is the repair if it holds the error below 0.5 m with one pass AND with two, and neither run without it does.
      The single pass is the repair if both runs with one pass hold and neither with two does. Otherwise both matter.

python -m labs.ch28.diag_passes OUT.json [--smoke]      (smoke: 20 sweeps, no verdict)"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial.transform import Rotation
from recon3d import spires as SP
from recon3d.odometry import Odometry, read_sweep
from recon3d.register import difference


def run(job):
    passes, gyro, count = job
    sweeps = SP.Sweeps("kb04"); ts, T_ref = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    ti, _, rate = SP.imu("kb04"); A = (np.linalg.inv(SP.T_BASE_LIDAR) @ SP.T_BASE_IMU)[:3, :3]

    def turn(t0, t1):
        k = (ti >= t0) & (ti < t1); R = np.eye(3)
        for w, h in zip(rate[k], np.diff(np.r_[ti[k], t1])):
            R = R @ Rotation.from_rotvec(A @ w * h).as_matrix()
        return R

    o = Odometry(passes=passes)
    for i in range(2550, 2550 + count):
        P, t = read_sweep(sweeps[i])
        o.step(P, t, turn(o.times[-1], float(np.median(t)))) if gyro and o.poses else o.step(P, t)
    G = SP.interp(ts, T_ref, o.times) @ SP.T_BASE_LIDAR; G = np.linalg.inv(G[0]) @ G
    e = np.array([difference(g, x) for g, x in zip(G, o.poses)])
    return dict(passes=passes, gyro=gyro, end_m=float(e[-1, 0]), end_deg=float(e[-1, 1]), worst_m=float(e[:, 0].max()))


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv; n = 20 if smoke else 200
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run, [(p, g, n) for p in (1, 2) for g in (False, True)]))
    for r in rows: print(r)
    out = dict(sweeps=n, rows=rows)
    if not smoke:
        at = {(r["passes"], r["gyro"]): r for r in rows}; held = {k: r["worst_m"] < 0.5 for k, r in at.items()}
        out["K1"] = bool(round(at[2, False]["end_m"], 1) == 2.1 and round(at[1, True]["end_m"], 2) == 0.10)
        out["verdict"] = ("gyroscope" if held[1, True] and held[2, True] and not held[1, False] and not held[2, False] else
                          "single pass" if held[1, True] and held[1, False] and not held[2, True] and not held[2, False] else "both matter")
        print("K1", "PASS" if out["K1"] else "FAIL", "| verdict:", out["verdict"])
    with open(sys.argv[1], "w") as f: json.dump(out, f, indent=1)
