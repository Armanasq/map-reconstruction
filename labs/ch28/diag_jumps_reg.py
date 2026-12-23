"""Chapter 28, diagnosis of the jumps: registration alone, against a map built with the reference, from the reference pose.

Rule written before the first run (H_reg): the odometry's per-sweep rotation error (cv: median 0.19 deg before 240 s,
0.59 deg after, against the reference; diag_gyro) comes from the registration step itself if, with drift removed
(map built from reference poses and reference de-skewing, every registration started at the reference pose), the
lab's settings still give a median per-sweep rotation error >= 0.10 deg in the window around the first jump. It is
attributed to the map's normals (H_normals) if, on top of that, KNN 20 or MAXPTS 100 halves that median. If the
median with the lab's settings is < 0.10 deg, H_reg is refuted: registration from a good start on a good map is
accurate, and the error comes from accumulation (map built from the odometry's own poses) or the prediction.

Note, 23 Dec: MAXPTS 100 with KNN 8 does not improve the normals, because the patch shrinks. diag_normals.py tests them.
"""
import os, sys, time, json
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[2]); sys.path.insert(0, ".")
os.environ.setdefault("SPIRES_ROOT", "data/spires")
import warnings; warnings.simplefilter("error")
import numpy as np
from scipy.spatial.transform import Rotation
from recon3d import spires as SP
import labs.ch28.odom as OD

OUT = Path("runs/ch28/diag_jumps"); OUT.mkdir(parents=True, exist_ok=True); OUT = OUT / "reg.json"
print(__doc__)
ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
sw = SP.Sweeps("kb04")
t_start = sw.t[0]

def rot_deg(R):
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec())))

def window(i0, i1, knn, maxpts, vox_s, warm=30):
    OD.KNN, OD.MAXPTS, OD.VOX_S = knn, maxpts, vox_s
    M = OD.Map(); errs_r, errs_t, iters = [], [], []
    for i in range(i0 - warm, i1):
        p, tau = OD.sweep_points(sw[i])
        if len(p) < 1000:
            continue
        t0 = float(np.median(tau))
        G = SP.interp(ts, T, tau) @ SP.T_BASE_LIDAR
        if not np.isfinite(G).all():
            continue
        G0 = SP.interp(ts, T, [t0])[0] @ SP.T_BASE_LIDAR
        rel = np.linalg.inv(G0) @ G; ps = np.einsum("nij,nj->ni", rel[:, :3, :3], p) + rel[:, :3, 3]
        src = OD.voxel_down(ps, OD.VOX_S)
        if i >= i0 and M.tree is not None:
            X, it = OD.register(src, M, G0)
            E = np.linalg.inv(G0) @ X
            errs_r.append(rot_deg(E[:3, :3])); errs_t.append(float(np.linalg.norm(E[:3, 3]))); iters.append(it)
        M.add(src @ G0[:3, :3].T + G0[:3, 3], G0[:3, 3])
    return np.array(errs_r), np.array(errs_t), np.array(iters)

res = {}
for name, (a, b) in (("early 100-125 s", (1000, 1250)), ("first jump 265-290 s", (2650, 2900))):
    for knn, maxpts, vox in ((8, 20, 0.5), (20, 20, 0.5), (8, 100, 0.5), (20, 100, 0.5), (8, 20, 0.25)):
        t0 = time.time(); er, et, it = window(a, b, knn, maxpts, vox)
        res[f"{name} knn{knn} maxpts{maxpts} vox{vox}"] = dict(med_r=float(np.median(er)), p90_r=float(np.percentile(er, 90)),
            med_t_cm=float(np.median(et) * 100), p90_t_cm=float(np.percentile(et, 90) * 100), cap=float(np.mean(it >= OD.ITERS)), n=len(er))
        print(f"{name:22s} knn {knn:2d} maxpts {maxpts:3d} vox {vox}: rot median {np.median(er):.3f} p90 {np.percentile(er, 90):.3f} deg, "
              f"trans median {np.median(et) * 100:.2f} p90 {np.percentile(et, 90) * 100:.2f} cm, at cap {np.mean(it >= OD.ITERS):.0%}, n {len(er)}, {time.time() - t0:.0f} s", flush=True)
with open(OUT, "w") as f:
    json.dump(res, f, indent=1)
