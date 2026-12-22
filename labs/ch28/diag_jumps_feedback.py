"""Chapter 28, diagnosis of the jumps: which part of the odometry's own state feeds the jump (H_feedback)?

Background: diag_jumps_replay (230-330 s replay) found 677 of 1000 sweeps with rotation error above 2 deg when the odometry runs
as built, and 0 when each registration starts from the reference pose. diag_jumps_basin refuted H_basin: a guess built from a
perfect history lands outside the registration's basin (5 deg, 50 cm) for only 2.4 % of sweeps in the jump window.
So the odometry's own state, not the constant-velocity model, must carry the error. Two parts of that state enter
each sweep: the previous pose X_prev (start of the guess) and the twist xi (guess extrapolation and de-skewing).

Rule written before the first run. Map built from the odometry's own poses in every cell (the system as built).
  twist_ref : xi replaced by the reference twist over the previous interval; X_prev the odometry's own
  start_ref : X_prev replaced by the reference pose of the previous sweep; xi the odometry's own
A part is named the carrier if replacing it alone cuts the sweeps with rotation error above 2 deg by at least 90 %
(from 677 to at most 68) while replacing the other does not. Both: either suffices (undecided between them);
neither: the carrier is the map built from the odometry's own poses together with the pose (diag_jumps_replay showed a
reference map alone leaves 173).

Note, 22 Dec 2026: in start_ref the twist is not wholly the odometry's own. It is computed from the reference's previous pose to
the new estimate, so the error of the odometry's previous pose is taken out of it too. The cell replaces more than its
name says; since it still did not remove the jumps, "neither" stands.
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

OUT = Path("runs/ch28/diag_jumps"); OUT.mkdir(parents=True, exist_ok=True); OUT = OUT / "feedback.json"
print(__doc__, flush=True)
ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
sw = SP.Sweeps("kb04")
I0, I1, WARM = 2300, 3300, 30

def ref_pose(t):
    return SP.interp(ts, T, [t])[0] @ SP.T_BASE_LIDAR

def replay(cell):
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
        Gp = ref_pose(t_prev)
        if cell == "twist_ref":
            xi = OD.log6(np.linalg.inv(ref_pose(t_prev - 0.1)) @ Gp) / 0.1
            src = OD.voxel_down(OD.deskew(p, tau, t0, xi), OD.VOX_S)
        Xs = Gp if cell == "start_ref" else X_prev
        X0 = Xs @ OD.exp6(xi * (t0 - t_prev))
        X, it = OD.register(src, M, X0)
        xi_new = OD.log6(np.linalg.inv(Xs) @ X) / (t0 - t_prev)
        src = OD.voxel_down(OD.deskew(p, tau, t0, xi if cell == "twist_ref" else xi_new), OD.VOX_S)
        Xm = X
        M.add(src @ Xm[:3, :3].T + Xm[:3, 3], Xm[:3, 3])
        E = np.linalg.inv(G0) @ X
        out.append((t0 - sw.t[0], float(np.linalg.norm(X[:3, 3] - G0[:3, 3])),
                    float(np.degrees(np.linalg.norm(Rotation.from_matrix(E[:3, :3]).as_rotvec()))), it))
        # the chain continues from the estimate in every cell (prediction from the reference uses G0 only as the start)
        xi = xi_new; X_prev, t_prev = X, t0
    return np.array(out)

res = {}
for cell in ("twist_ref", "start_ref"):
    t1 = time.time(); a = replay(cell); n2 = int((a[:, 2] > 2).sum())
    res[cell] = dict(max_pos_m=float(a[:, 1].max()), over2deg=n2, median_rot_deg=float(np.median(a[:, 2])), rows=a.tolist())
    print(f"{cell}: sweeps with rotation error > 2 deg {n2} of {len(a)}, largest position error {a[:, 1].max():.2f} m, rotation median {np.median(a[:, 2]):.3f} deg, {time.time() - t1:.0f} s", flush=True)
with open(OUT, "w") as f:
    json.dump(res, f)
