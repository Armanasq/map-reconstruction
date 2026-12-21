"""Chapter 28, diagnosis of the jumps: replay 230-330 s from the reference, then swap one stage at a time for the truth.

Rule written before the first run.
R0 (the replay is a valid diagnostic): the cv odometry, started at the reference pose with a map built from the reference
   over the 3 s before 230 s, then running on its own (own prediction, own map), reaches a position error above 1 m
   against the reference within 230-330 s. If not, the jump needs more history than this window and the factor cells
   below are not interpreted.
Factor cells (prediction x map), each started the same way:
   P_cv  M_own  the odometry as it is (R0)
   P_ref M_own  each registration started from the reference pose; map built from the odometry's own poses
   P_cv  M_ref  own prediction chain; the map is fed with reference-placed sweeps
   P_ref M_ref  both replaced (registration error alone, as in diag_jumps_reg)
A factor is named the cause if replacing it alone brings the largest position error in the window below 0.3 m while
the other single replacement does not. If both single replacements remove it, the two interact (undecided); if
neither does, the cause is outside both (de-skewing was refuted by the oracle run; what remains is the registration
from a good start, measured in diag_jumps_reg).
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

OUT = Path("runs/ch28/diag_jumps"); OUT.mkdir(parents=True, exist_ok=True); OUT = OUT / "replay.json"
print(__doc__, flush=True)
ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
sw = SP.Sweeps("kb04")
I0, I1, WARM = 2300, 3300, 30

def ref_pose(t):
    return SP.interp(ts, T, [t])[0] @ SP.T_BASE_LIDAR

def replay(pred, mapsrc):
    M = OD.Map(); X_prev = t_prev = xi = None; out = []
    for i in range(I0 - WARM, I1):
        p, tau = OD.sweep_points(sw[i])
        if len(p) < 1000:
            continue
        t0 = float(np.median(tau)); G0 = ref_pose(t0)
        if i < I0:                                          # warm-up: reference-placed, reference de-skewed
            G = SP.interp(ts, T, tau) @ SP.T_BASE_LIDAR; rel = np.linalg.inv(G0) @ G
            ps = np.einsum("nij,nj->ni", rel[:, :3, :3], p) + rel[:, :3, 3]; src = OD.voxel_down(ps, OD.VOX_S)
            M.add(src @ G0[:3, :3].T + G0[:3, 3], G0[:3, 3])
            if X_prev is not None:
                xi = OD.log6(np.linalg.inv(X_prev) @ G0) / (t0 - t_prev)
            X_prev, t_prev = G0, t0; continue
        src = OD.voxel_down(OD.deskew(p, tau, t0, xi), OD.VOX_S)
        X0 = G0 if pred == "ref" else X_prev @ OD.exp6(xi * (t0 - t_prev))
        X, it = OD.register(src, M, X0)
        xi_new = OD.log6(np.linalg.inv(X_prev) @ X) / (t0 - t_prev)
        src = OD.voxel_down(OD.deskew(p, tau, t0, xi_new), OD.VOX_S)
        Xm = G0 if mapsrc == "ref" else X
        M.add(src @ Xm[:3, :3].T + Xm[:3, 3], Xm[:3, 3])
        E = np.linalg.inv(G0) @ X
        out.append((t0 - sw.t[0], float(np.linalg.norm(X[:3, 3] - G0[:3, 3])),
                    float(np.degrees(np.linalg.norm(Rotation.from_matrix(E[:3, :3]).as_rotvec()))), it))
        # the chain continues from the estimate in every cell (prediction from the reference uses G0 only as the start)
        xi = xi_new; X_prev, t_prev = X, t0
    return np.array(out)

res = {}
for pred, mapsrc in (("cv", "own"), ("ref", "own"), ("cv", "ref"), ("ref", "ref")):
    t1 = time.time(); a = replay(pred, mapsrc)
    k = int(np.argmax(a[:, 1])); first = a[np.argmax(a[:, 1] > 1.0), 0] if (a[:, 1] > 1.0).any() else None
    res[f"P_{pred} M_{mapsrc}"] = dict(max_pos_m=float(a[:, 1].max()), at_s=float(a[k, 0]), first_over_1m_s=first,
                                       median_rot_deg=float(np.median(a[:, 2])), p90_rot_deg=float(np.percentile(a[:, 2], 90)), rows=a.tolist())
    print(f"P_{pred:3s} M_{mapsrc:3s}: largest position error {a[:, 1].max():.2f} m at {a[k, 0]:.1f} s, first above 1 m at {first}, "
          f"rotation error median {np.median(a[:, 2]):.3f} p90 {np.percentile(a[:, 2], 90):.3f} deg, {time.time() - t1:.0f} s", flush=True)
with open(OUT, "w") as f:
    json.dump(res, f)
