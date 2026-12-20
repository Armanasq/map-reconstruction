"""Cause test: what does the occlusion test of colour.py remove on open ground?

    python -W error -m labs.ch37.diag_occl OUT.json

Observation (hands-on page, camera 1 image 130 s after the start, map of the 10 s around it): of 36,189 map points
that project into the image, the test removes 3,205, and they lie in bands on the lawn and path, where nothing stands
between the camera and the ground.
Hypothesis H_grazing: on a surface seen at a grazing angle the range inside one 4 x 4 pixel cell spreads by more than
the tolerance max(0.10 m, 2 % of range), so points behind the nearest one in their own cell are removed although they
lie on the same surface.
Test: for every projecting point, the incidence angle between its viewing ray and its surface normal (Open3D, 20
neighbours within 0.3 m) and the range spread of its cell. Rule, written before running: H_grazing is supported if at
least 80 % of the removed points have incidence above 70 deg and their median cell spread exceeds the median
tolerance, and fewer than 2 % of the projecting points with incidence below 60 deg are removed; refuted otherwise.
"""
import json, sys, zipfile
from pathlib import Path

import numpy as np
import open3d as o3d

from labs.ch37 import colour as CO
from recon3d import spires as SP

if __name__ == "__main__":
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); S = SP.Sweeps("kb04")
    z = zipfile.ZipFile(SP.seq_dir("kb04") / "raw/images.zip")
    names = sorted(n for n in z.namelist() if n.startswith("cam1/") and n.endswith(".jpg"))
    ti_all = np.array([float(Path(n).stem) for n in names]); ti = ti_all[int(np.argmin(np.abs(ti_all - (ts[0] + 130))))]
    cam = CO.cameras()[1]; Twb = SP.interp(ts, T, [ti])[0]; Tc = SP.T_CAM_LIDAR[1] @ np.linalg.inv(SP.T_BASE_LIDAR) @ np.linalg.inv(Twb)
    M = CO.build_map(S, ts, T, ti - 5, ti + 5); Pc = M @ Tc[:3, :3].T + Tc[:3, 3]
    i_all, uv = CO.visible(cam, Pc, False); i_vis, _ = CO.visible(cam, Pc, True); removed = ~np.isin(i_all, i_vis)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(M)); pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.3, max_nn=20))
    n = np.asarray(pc.normals)[i_all]; ray = M[i_all] - np.linalg.inv(Tc)[:3, 3]; ray /= np.linalg.norm(ray, axis=1)[:, None]
    inc = np.degrees(np.arccos(np.clip(np.abs(np.einsum("ij,ij->i", n, ray)), 0, 1)))
    d = np.linalg.norm(Pc[i_all], axis=1); nc = (cam.w + CO.CELL - 1) // CO.CELL; cell = (uv[:, 1] // CO.CELL).astype(np.int64) * nc + (uv[:, 0] // CO.CELL).astype(np.int64)
    lo = np.full(cell.max() + 1, np.inf); hi = np.full(cell.max() + 1, -np.inf); np.minimum.at(lo, cell, d); np.maximum.at(hi, cell, d)
    spread = (hi - lo)[cell]; tol = np.maximum(CO.TOL, CO.TOL_REL * d)
    res = dict(projecting=int(len(i_all)), removed=int(removed.sum()),
               removed_share_incidence_over_70=float((inc[removed] > 70).mean()),
               removed_median_spread_m=float(np.median(spread[removed])), removed_median_tolerance_m=float(np.median(tol[removed])),
               removed_share_among_incidence_under_60=float(removed[inc < 60].mean()), points_incidence_under_60=int((inc < 60).sum()),
               removed_median_range_m=float(np.median(d[removed])), all_median_range_m=float(np.median(d)))
    res["H_grazing"] = "supported" if (res["removed_share_incidence_over_70"] >= 0.8 and res["removed_median_spread_m"] > res["removed_median_tolerance_m"]
                                       and res["removed_share_among_incidence_under_60"] < 0.02) else "refuted"
    print(json.dumps(res, indent=1)); Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
