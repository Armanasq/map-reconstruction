"""Chapter 9, fourth cause test for P2 (cam1's roll minimum at +0.30 deg): is the published cam1 extrinsic turned?

    python -W error -m labs.ch09.diag_rig SPARSE_MODEL_DIR OUT_JSON

The scans of project.py compare images with LiDAR points, camera by camera. Chapter 33's COLMAP model of the same walk
uses the images alone and holds cam0 and cam1 (and cam2) of hundreds of frames, so it measures the rotation between two
cameras without the LiDAR. If the scan minima w_c (rotation vectors in each camera's axes) were errors of the published
extrinsics, the published relative rotation R_10 would be off by w_1 - R_10 w_0. COLMAP measures how far it is off.

Rule, written before running, for cam1 against cam0, component about cam1's optical axis (roll):
 H_extrinsic refuted if the scans imply at least 0.15 deg there and COLMAP finds less than a third of it;
 supported if COLMAP finds at least two thirds of what the scans imply, with the same sign; undecided otherwise.
Known answer: COLMAP's median total angle must equal Chapter 33's published 0.072 deg (cam1) and 0.133 deg (cam2) within 0.001.
"""
import json, sys
from pathlib import Path
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation
from recon3d import spires as SP


def main(model, out):
    P = json.loads(Path("results/ch09/project/full/project.json").read_text())["cameras"]
    w = {c: np.array([P[f"cam{c}"]["P2"]["axes"][k]["best_deg"] for k in "xyz"]) for c in range(3)}
    pose = {}
    for im in pycolmap.Reconstruction(model).images.values():
        if im.has_pose:
            cf = im.cam_from_world; cf = cf() if callable(cf) else cf; pose[int(im.name[:5]), int(im.name[7])] = cf.rotation.matrix()
    res = {}
    for c in (1, 2):
        R = SP.T_CAM_LIDAR[c][:3, :3] @ SP.T_CAM_LIDAR[0][:3, :3].T; both = [k for k, q in pose if q == 0 and (k, c) in pose]
        v = np.degrees(np.array([Rotation.from_matrix(pose[k, c] @ pose[k, 0].T @ R.T).as_rotvec() for k in both]))     # measured = Exp(v) published
        med = np.median(v, 0); se = 1.4826 * np.median(np.abs(v - med), 0) * 1.2533 / np.sqrt(len(v)); imp = w[c] - R @ w[0]
        res[f"cam{c}"] = dict(frames=len(both), scan_minima_deg=w[c].tolist(), implied_by_scans_deg=imp.tolist(), colmap_deg=med.tolist(), colmap_se_deg=se.tolist(),
                              median_angle_deg=float(np.median(np.linalg.norm(v, axis=1))))
    a, b = res["cam1"]["implied_by_scans_deg"][2], res["cam1"]["colmap_deg"][2]
    res["KNOWN"] = bool(abs(res["cam1"]["median_angle_deg"] - 0.07203) < 1e-3 and abs(res["cam2"]["median_angle_deg"] - 0.13343) < 1e-3)
    res["H_extrinsic"] = "undecided" if abs(a) < 0.15 else "refuted" if abs(b) < abs(a) / 3 else "supported" if b * a > 0 and abs(b) >= 2 * abs(a) / 3 else "undecided"
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
