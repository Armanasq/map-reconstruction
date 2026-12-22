"""Chapter 31: F1 measures the refined poses against the reference. Which of the two agrees better with the survey?

    WORKERS=n CH31_FIXED=1 python -W error -m labs.ch31.diag_judge POSES_NPZ OUT_JSON

POSES_NPZ: poses.npz of refine.py --inject (truth = the reference, start = with injected errors, refined). Each set of poses places the same sweeps, all
de-skewed the same way (gyroscope). Points on walls, ground and roofs, 0.1 m voxels, 60 s. Each cloud is first moved by one rigid transform that fits it to the
survey (point-to-plane, from the identity, matches within 0.2 m), so that neither gains from the frame the reference was made in. Then: median distance to
the survey of the points within 0.3 m of it, and precision at 5 cm. Evaluation only.

Rule, written before running: the reference limits F1 if the refined poses give a smaller median distance and a higher precision than the reference; the
refinement is still at fault if both are worse; else undecided. F1 keeps its verdict either way.
"""
import json, sys
from pathlib import Path
import numpy as np
import open3d as o3d
from labs.ch28 import odom as O
from labs.ch31 import refine as RF
from recon3d import spires as SP
from recon3d.pcd import read_pcd, xyz


def main(poses, out):
    z = np.load(poses); tb = z["t"]; sw = SP.Sweeps(RF.KEY); sid = np.searchsorted(sw.t, tb, "right") - 1; RF._G.update(sw=sw, gyro=RF.gyroscope(tb[0], tb[-1])); RF._init(tb, z["truth"], sid)
    G = xyz(read_pcd(SP.tls_path(RF.KEY))).astype(float); lo, hi = z["truth"][:, :3, 3].min(0) - 40, z["truth"][:, :3, 3].max(0) + 40; G = O.voxel_down(G[((G > lo) & (G < hi)).all(1)], 0.04)
    s = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(G)); s.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.2, max_nn=20)); res = {}; R = RF.RG.reg
    for name in ("truth", "start", "refined"):
        X = z[name]; P = np.vstack([O.voxel_down(RF.sweep_world(i, tb, X, sid), 0.1) @ X[i][:3, :3].T + X[i][:3, 3] for i in range(0, len(tb), 2)]); P = O.voxel_down(P, 0.03)
        c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)); f = R.registration_icp(c, s, 0.2, np.eye(4), R.TransformationEstimationPointToPlane(), R.ICPConvergenceCriteria(max_iteration=40)); c.transform(f.transformation)
        d = np.asarray(c.compute_point_cloud_distance(s)); res[name if name != "truth" else "reference"] = dict(points=len(P), moved_cm=float(100 * np.linalg.norm(f.transformation[:3, 3])), median_mm=float(1e3 * np.median(d[d < 0.3])), precision_5cm=float(np.mean(d < 0.05)))
        print(name, res[name if name != "truth" else "reference"], flush=True)
    a, b = res["refined"], res["reference"]; better = (a["median_mm"] < b["median_mm"], a["precision_5cm"] > b["precision_5cm"]); res["verdict"] = "the reference limits F1" if all(better) else "the refinement is at fault" if not any(better) else "undecided"
    Path(out).write_text(json.dumps(res, indent=1)); print(res["verdict"])


if __name__ == "__main__":
    main(*sys.argv[1:3])
