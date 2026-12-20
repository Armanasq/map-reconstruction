"""Third cause test for F1 of refine.py (H_gauge refuted 4.08 cm; H_twist refuted 4.62 cm with true de-skewing).

    python -W error -m labs.ch31.diag_f1c POSES_NPZ OUT.json

Hypothesis H_degen: point-to-plane registration constrains a pose only along the surface normals it sees; where the
translation information is weak in one direction, the refinement moves the pose freely along it, so rotation improves
(it did, 0.30 -> 0.15 deg) while position gets worse.
Test: for every sweep, the point-to-plane information of its refined pose against the map of the other parity built
from the refined poses (labs/ch27 information(), translation block); the refined position error is split along the
weakest and the strongest eigenvector of that block. Rule, written before running: H_degen is supported if the median
error along the weakest direction is at least twice that along the strongest, and the median error with the weakest
component removed is at most half of the injected median (1.51 cm); refuted otherwise.
"""
import json, sys
from pathlib import Path

import numpy as np
import open3d as o3d

from labs.ch27 import register as RG
from labs.ch28 import odom as O
from labs.ch31 import refine as RF
from recon3d import spires as SP

if __name__ == "__main__":
    z = np.load(sys.argv[1]); t, Xr, Xt, X0 = z["t"], z["refined"], z["truth"], z["start"]
    sw = SP.Sweeps(RF.KEY); RF._G["sw"] = sw; sid = np.searchsorted(sw.t, t, "right") - 1
    par = (np.floor((t - t[0]) / RF.BLOCK).astype(int) % 2); maps = RF.build_maps(t, Xr, sid, par); RF._init(t, Xr, sid)
    rows = []
    for i in range(len(t)):
        p = O.voxel_down(RF.sweep_world(i, t, Xr, sid), RF.VOX_SRC); S = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p))
        I = RG.information(S, maps[1 - par[i]], Xr[i])[3:, 3:]; w, V = np.linalg.eigh(I)
        e = Xr[i][:3, 3] - Xt[i][:3, 3]; c = V.T @ e
        rows.append((abs(c[0]), abs(c[2]), float(np.linalg.norm(c[1:])), float(w[0] / max(w[2], 1e-12))))
    r = np.array(rows); inj = float(np.median(np.linalg.norm(X0[:, :3, 3] - Xt[:, :3, 3], axis=1)))
    res = dict(sweeps=len(r), injected_median_m=inj, median_along_weakest_m=float(np.median(r[:, 0])), median_along_strongest_m=float(np.median(r[:, 1])),
               median_without_weakest_m=float(np.median(r[:, 2])), median_eigen_ratio=float(np.median(r[:, 3])))
    res["H_degen"] = "supported" if (res["median_along_weakest_m"] >= 2 * res["median_along_strongest_m"] and res["median_without_weakest_m"] <= inj / 2) else "refuted"
    print(json.dumps(res, indent=1)); Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
