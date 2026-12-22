"""What does COLMAP's half-pixel convention change in the lab's smoke reconstruction?

    SFM_THREADS=8 python -W error -m labs.ch33.diag_half_pixel OUT_DIR OUT_JSON [--frames N] [--repeats N]

The lab passes Kalibr's principal points to COLMAP unchanged. COLMAP's FAQ (version 4.2.1, "Using calibration from
OpenCV, Kalibr, or other tools") says: "COLMAP places the origin at the top-left corner of the image, so the center of
the top-left pixel is at (0.5, 0.5)", "OpenCV and Kalibr place integer coordinates at pixel centers", and "To convert a
principal point from OpenCV/Kalibr to COLMAP, add 0.5 to both cx and cy". This script runs the smoke pipeline of
sfm.py (60 s at 2 Hz, 119 frames, 357 images) with the principal points of all three cameras at +0 and at +0.5 px on
both axes, everything else equal, and scores each run with sfm.evaluate. The survey and the reference trajectory are
used for scoring only.

Everything from here to "Results" was written before the first run of this script.

Hypothesis. The missing half pixel turns the rays of each camera by about 0.5 / 698 rad = 0.041 deg per axis. Between
two images of the same camera that turn is nearly shared, and bundle adjustment absorbs it in the poses. Between two
cameras mounted at 90 deg to each other it is not shared, so it appears in the relative rotation of the rig and almost
nowhere else.

Predictions for the 60 s run, as the mean over runs at +0.5 px minus the mean over runs at +0 px:
 P1 ATE: changes by less than 0.008 m in either direction (published smoke value 0.080 m)
 P2 rig rotation error (S2's medians, cam0-cam1 0.057 deg and cam0-cam2 0.118 deg in the published smoke): both
    fall, each by 0.010 to 0.050 deg. The hand calculation for independent cameras is 0.058 deg for either pair, and
    the 20 s window of the engineering page measured changes of 0.020 and 0.044 deg. The sign is the informative part:
    Kalibr's rotations are only consistent with Kalibr's own pixel convention
 P3 points: the median distance to the survey changes by less than 0.010 m in either direction (published 0.098 m)
 P4 mean reprojection error: falls by 0.0005 to 0.005 px (the 20 s window gave 0.0016 px)
 P5 registered images: 357 of 357 in one model in every run, so no change

Run-to-run variation. COLMAP is seeded but threaded, and the two published smoke runs of one setting differ (ATE
0.0798 and 0.0788 m, points' median 0.0985 and 0.0974 m, rotations 0.0574 and 0.0574, 0.1188 and 0.1181 deg). Each
setting is therefore run three times from the images on, in fresh folders, in the order +0, +0.5, +0.5, +0, +0, +0.5,
so that a drift of the machine's load does not fall on one setting. With the pooled standard deviation s of the two
groups of three, a difference D of the means is detected if |D| > 4.604 s sqrt(2/3) = 3.76 s (two-sided t test, 4
degrees of freedom, 1 % level, which keeps six measures together below about 6 %) and the two groups do not overlap.

Answerability. The spread of the published pair (difference / sqrt(2), one degree of freedom, so a rough figure) gives
smallest detectable differences of 2.6 mm in ATE, 3.0 mm in the points' median, 0.0001 and 0.002 deg in the rotations.
All are below the thresholds of the next paragraph, so the question can be answered with three runs per setting.

Criterion. The correction matters for a measure if the difference is detected and is at least 10 % of the published
smoke value: 0.0080 m of ATE, 0.0057 deg (cam0-cam1), 0.0119 deg (cam0-cam2), 0.0098 m of points' median, 10 % of the
+0 runs' mean reprojection error (no value was published), and 1 % of the images (4) for registration. It does not
matter for a measure if the whole 99 % interval D +- 3.76 s lies inside that threshold. Otherwise the measure is
undecided. The correction matters for the reconstruction if it matters for ATE, the points or registration; it matters
for the rig check if it matters for either rotation.

Reported beside the criterion, not part of it: a paired comparison that has almost no run-to-run variation. Each +0
model is adjusted twice more with the intrinsics fixed, once unchanged and once with its principal points moved by
+0.5 px, and both are scored. It keeps the matches and tracks of the +0 run, so it leaves out what the correction
changes in verification and registration. Also reported: the mean rotation vector of the rig error, the rig
baselines and the number of verified inlier matches.

Checks on the script:
 K1 (known answer, published) sfm.py's S1: the scoring returns 0.07 m within 0.01 m for the dataset's own trajectory
 K2 (accounting) the intrinsics in every finished model equal the Kalibr file's plus the offset, to 1e-9: the parameter
    arrived and nothing refined it
 K3 (everything else equal) the stored keypoints and descriptors are byte-identical in all runs
 K4 sfm.py's S3 in every run
 K5 (known answer, hand calculation) moving a camera's principal point by (0.5, 0.5) px turns the ray at its centre by
    0.5 sqrt(1/fx^2 + 1/fy^2), 0.058 deg, as Fisheye.unproject sees it, within 1 %
The tiny run (--frames 20 --repeats 1, 10 s) only shows that the script works end to end. With one run per setting it
has no spread, so it gives no verdict.
History. The first tiny run stopped while comparing the settings: neither reconstruction held a cam1 image, so the
cam0-cam1 rotation did not exist. Such a measure is now reported as not measured. Hypothesis, predictions, thresholds
and criterion were not changed, and no 60 s run had been made.

Results (results/ch33/diag_half_pixel.json), added after the 60 s runs. K1 to K5 PASS, no warnings, all six predictions
held. Mean at +0.5 px minus mean at +0 px, with the 99 % interval:
 ATE                     +0.0017 m  (-0.0012 to +0.0045)     not detected, does not matter
 points' median          -0.0003 m  (-0.0036 to +0.0031)     not detected, does not matter
 registered images        0 (357 of 357 in one model in every run)      does not matter
 mean reprojection error -0.0027 px (-0.0031 to -0.0023)     detected, below the threshold, does not matter
 rotation cam0-cam1      -0.0147 deg (-0.0172 to -0.0122), from 0.0570 to 0.0422 deg    matters
 rotation cam0-cam2      -0.0263 deg (-0.0281 to -0.0245), from 0.1190 to 0.0927 deg    matters
So the correction does not matter for the reconstruction and matters for the rig check. sfm.build keeps 0.0 as its
default so that the published records keep their meaning.
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pycolmap
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from recon3d import spires as SP
from recon3d.camera import Fisheye
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord
from labs.ch33 import sfm as S

HALF = 0.5; T99 = 4.604                                               # Student t, 4 degrees of freedom, two-sided 1 %
ORDER = [("p00", 1), ("p05", 1), ("p05", 2), ("p00", 2), ("p00", 3), ("p05", 3)]
OFFSET = dict(p00=0.0, p05=HALF)
PUBLISHED = dict(ate_m=0.0798, rot_cam1_deg=0.0574, rot_cam2_deg=0.1188, points_median_m=0.0985)
PREDICT = dict(ate_m=(-0.008, 0.008), rot_cam1_deg=(-0.050, -0.010), rot_cam2_deg=(-0.050, -0.010),
               points_median_m=(-0.010, 0.010), reprojection_px=(-0.005, -0.0005), registered=(0, 0))


def database_summary(path):
    db = pycolmap.Database.open(path); h = hashlib.sha256(); n = 0
    for im in sorted(db.read_all_images(), key=lambda im: im.name):
        k = db.read_keypoints(im.image_id); d = db.read_descriptors(im.image_id)
        h.update(im.name.encode()); h.update(np.asarray(k).tobytes()); h.update(np.asarray(getattr(d, "data", d)).tobytes()); n += len(k)
    r = dict(keypoints=n, features_sha256=h.hexdigest(), matches=int(db.num_matches()), inlier_matches=int(db.num_inlier_matches()))
    db.close(); return r


def largest(models):
    return max(models.values(), key=lambda m: m.num_reg_images())


def rig_vector(rec):
    """Mean rotation vector (deg, in camera c's frame) of the estimated cam0 -> camc rotation against the calibrated one."""
    R = {(int(im.name[:5]), int(im.name[7])): im.cam_from_world().matrix()[:3, :3] for im in rec.images.values() if im.has_pose}
    out = {}
    for c in (1, 2):
        Rc = SP.T_CAM_LIDAR[c][:3, :3] @ SP.T_CAM_LIDAR[0][:3, :3].T
        v = [Rotation.from_matrix(R[k, c] @ R[k, 0].T @ Rc.T).as_rotvec(degrees=True) for k, cc in R if cc == 0 and (k, c) in R]
        out[f"cam{c}"] = np.mean(v, 0).tolist() if v else None
    return out


def score(models, fr, tree):
    res, S2, S3, traj, pts, _ = S.evaluate(models, fr, 3 * len(fr), tree); big = largest(models)
    return dict(models=res["models"], registered=S3["largest"], S2_PASS=S2["PASS"], S3_PASS=S3["PASS"], ate_m=traj["ate_m"], poses=traj["poses"],
                rot_cam1_deg=S2["cam0-cam1"]["rot_err_median"], rot_cam2_deg=S2["cam0-cam2"]["rot_err_median"],
                rig_frames=[S2["cam0-cam1"]["frames"], S2["cam0-cam2"]["frames"]], rig_error_vector_deg=rig_vector(big),
                baseline_cam1_mm=S2["cam0-cam1"]["baseline_mm_median"], baseline_cam2_mm=S2["cam0-cam2"]["baseline_mm_median"],
                points=pts["points"], points_median_m=pts["median_m"], points_within_5cm=pts["within_5cm"], points_within_10cm=pts["within_10cm"],
                reprojection_px=float(big.compute_mean_reprojection_error()))


def intrinsics_error(rec, offset):
    """Largest |model - (Kalibr file + offset)| over the cameras; the camera of an image is read from its name."""
    e = 0.0
    for im in rec.images.values():
        K = S.CAMS[int(im.name[7])]; want = np.array([K.fx, K.fy, K.cx + offset, K.cy + offset, *K.k])
        e = max(e, float(np.abs(np.array(rec.cameras[im.camera_id].params) - want).max()))
    return e


def readjust(sparse, offset, ran):
    """The model stored in sparse, principal points moved by offset, bundle-adjusted with fixed intrinsics."""
    rec = pycolmap.Reconstruction(sparse)
    for cid, c in rec.cameras.items():
        p = np.array(c.params); p[2:4] += offset; c.params = p; rec.cameras[cid] = c
    o = pycolmap.BundleAdjustmentOptions(); o.refine_focal_length = False; o.refine_principal_point = False; o.refine_extra_params = False
    o.print_summary = False; o.ceres.solver_options.num_threads = S.THREADS
    pycolmap.bundle_adjustment(rec, o)
    assert intrinsics_error(rec, offset) < 1e-9
    return {ran: rec}


def compare(a, b, thr):
    """Difference b - a of two groups of runs with the docstring's detection rule and threshold."""
    if None in a or None in b:
        return dict(p00=a, p05=b, difference=None, threshold=thr, verdict="not measured (a run registered no such camera pair)")
    a, b = np.array(a, float), np.array(b, float); D = float(b.mean() - a.mean()); r = dict(p00=a.tolist(), p05=b.tolist(), difference=D, threshold=thr)
    if len(a) != 3 or len(b) != 3:
        return dict(r, verdict="none (needs three runs per setting)")
    s = float(np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)); half = T99 * s * np.sqrt(2 / 3)
    det = bool(abs(D) > half and (a.max() < b.min() or b.max() < a.min()))
    v = "matters" if det and abs(D) >= thr else "does not matter" if abs(D) + half < thr else "undecided"
    return dict(r, pooled_sd=s, interval99=[D - half, D + half], detected=det, verdict=v)


def ray_turn():
    """K5: turn (deg) of the ray at a camera's centre pixel when the principal point moves by half a pixel per axis."""
    out = []
    for K in S.CAMS:
        M = Fisheye(**{**K.__dict__, "cx": K.cx + HALF, "cy": K.cy + HALF}); u = np.array([[K.cx, K.cy]])
        a, b = K.unproject(u)[0], M.unproject(u)[0]
        out.append((float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))), float(np.degrees(HALF * np.hypot(1 / K.fx, 1 / K.fy)))))
    return out


def main(out, dst, n_frames, repeats):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); order = [(p, i) for p, i in ORDER if i <= repeats]
    with RunRecord(out, dict(frames=n_frames, repeats=repeats, threads=S.THREADS, seed=33, offsets_px=[0.0, HALF]), [SP.tls_path(S.KEY)]) as rec:
        turn = ray_turn(); K5 = dict(measured_deg=[t[0] for t in turn], hand_deg=[t[1] for t in turn], PASS=bool(all(abs(a / b - 1) < 0.01 for a, b in turn)))
        print("K5", K5, flush=True)
        tc, Tc = SP.tum(SP.seq_dir(S.KEY) / "processed/trajectory/colmap-tum.txt"); s1 = S.ate(tc, Tc[:, :3, 3], False)[0]["ate_m"]
        K1 = dict(ate_m=s1, PASS=bool(abs(s1 - 0.07) <= 0.01)); print("K1", K1, flush=True)
        img = S.Images(); fr = S.frames(img, True)[:n_frames]; runs = {}
        for p, i in order:                                                     # a run that finished before is read back, never rebuilt
            d = out / f"{p}_{i}"; done = d / "done.json"
            if not done.exists():
                if d.exists():
                    raise SystemExit(f"{d.name} is unfinished: give a fresh output folder")
                t0 = time.time(); S.build(d, img, fr, pp_offset=OFFSET[p]); done.write_text(json.dumps(dict(seconds=time.time() - t0, frames=len(fr))))
            m = json.loads(done.read_text())
            if m["frames"] != len(fr):
                raise SystemExit(f"{d.name} holds {m['frames']} frames, not {len(fr)}")
            runs[p, i] = dict(offset_px=OFFSET[p], sfm_seconds=m["seconds"], **database_summary(d / "database.db")); print(p, i, runs[p, i], flush=True)
        tree = cKDTree(xyz(read_pcd(SP.tls_path(S.KEY))).astype(np.float64)); paired = []
        for p, i in order:
            sp = out / f"{p}_{i}/sparse"; ms = {int(q.name): pycolmap.Reconstruction(q) for q in sorted(sp.iterdir()) if q.is_dir()}
            runs[p, i].update(score(ms, fr, tree), intrinsics_error=max(intrinsics_error(m, OFFSET[p]) for m in ms.values())); print(p, i, runs[p, i], flush=True)
            if p == "p00":
                k = max(ms, key=lambda k: ms[k].num_reg_images())
                pair = {q: score(readjust(sp / str(k), OFFSET[q], k), fr, tree) for q in OFFSET}; paired.append(dict(run=i, **pair)); print("paired", i, pair, flush=True)
        a, b = ([runs[p, i] for i in range(1, repeats + 1)] for p in OFFSET)
        thr = {k: 0.1 * v for k, v in PUBLISHED.items()} | dict(reprojection_px=0.1 * float(np.mean([r["reprojection_px"] for r in a])), registered=0.01 * 3 * len(fr))
        cmp = {k: compare([r[k] for r in a], [r[k] for r in b], thr[k]) for k in thr}
        for k, (lo, hi) in PREDICT.items():
            cmp[k]["prediction"] = [lo, hi]; D = cmp[k]["difference"]; cmp[k]["prediction_held"] = None if D is None else bool(lo <= D <= hi)
            cmp[k]["paired_differences"] = [None if None in (q["p05"][k], q["p00"][k]) else q["p05"][k] - q["p00"][k] for q in paired]
        R = list(runs.values())
        K2 = dict(largest_error=max(r["intrinsics_error"] for r in R)); K2["PASS"] = bool(K2["largest_error"] < 1e-9)
        K3 = dict(distinct=len({r["features_sha256"] for r in R})); K3["PASS"] = K3["distinct"] == 1
        K4 = dict(PASS=bool(all(r["S3_PASS"] for r in R)))
        yes = lambda *ks: "matters" if any(cmp[k]["verdict"] == "matters" for k in ks) else "does not matter" if all(cmp[k]["verdict"] == "does not matter" for k in ks) else "undecided"
        res = dict(frames=len(fr), images=3 * len(fr), repeats=repeats, threads=S.THREADS, checks=dict(K1=K1, K2=K2, K3=K3, K4=K4, K5=K5), measures=cmp,
                   verdict=dict(reconstruction=yes("ate_m", "points_median_m", "registered"), rig_check=yes("rot_cam1_deg", "rot_cam2_deg")),
                   runs=[dict(setting=p, repeat=i, **r) for (p, i), r in runs.items()], paired=paired)
        Path(dst).write_text(json.dumps(res, indent=1))
        for k in ("checks", "measures", "verdict"):
            print(k, json.dumps(res[k], indent=1), flush=True)


if __name__ == "__main__":
    arg = lambda k, d: int(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    main(sys.argv[1], sys.argv[2], arg("--frames", 120), arg("--repeats", 3))
