"""Chapter 33: structure from motion with COLMAP (pycolmap) on the three fisheye cameras of Keble College 04.

    python -W error -m labs.ch33.sfm OUT_DIR [--smoke]

Input: raw/images.zip. A frame is one instant; its three images (cam0, cam1, cam2) are written as
images/{frame:05d}_c{cam}.jpg, so that the sorted names interleave the cameras in time. Each camera keeps its Kalibr
calibration (OPENCV_FISHEYE, which is the equidistant model of Chapter 7) and the mapper does not refine it.
Pipeline: SIFT (up to 8,192 features per image), sequential matching (each image with the next 15 in name order,
that is five frames of all three cameras, plus quadratic steps), incremental mapping with COLMAP's defaults
otherwise, seeded. No loop detection: it needs a vocabulary tree, which the lab does not build (Chapter 30 closes
loops). Nothing from the reference trajectory or the survey enters the reconstruction.

Scoring, afterwards:
 trajectory  the centres of the registered cam0 images are aligned to the reference's cam0 centres by a similarity
             transform (Umeyama 1991 with scale, because images give no scale); then the way from the camera to the
             base is added in metres, and the ATE is the RMS of the remaining position errors. Until 23 Dec 2026 it
             was added before the fit, in the model's unit, and the records in results/ch33 have that mistake
             (diag_lever.py)
 rig         for frames with cam0 and cam1 (or cam2) registered in the same model, the relative rotation of the two
             cameras against the calibrated one, and the length of their baseline after scaling, against 77 mm
 points      the sparse 3D points, moved by the same similarity, against the survey: median distance and the share
             within 5 and 10 cm (precision, as in Tao et al. 2025)

Answerability, before the first run. The reference is good to 1-2 cm; the published COLMAP result on this sequence
is an ATE of 0.07 m (Tao et al. 2025, Table 3), made with loop detection and all images. Differences of a few cm
are therefore measurable, and the rig rotation is known from Kalibr to better than 0.1 deg.

Checks, written before the first run:
 S1 (known answer, published) the scoring code, given the dataset's own COLMAP trajectory (processed/trajectory/
    colmap-tum.txt) and an SE(3) alignment as in the paper, returns an ATE of 0.07 m within 0.01 m
 S2 (independent: the Kalibr calibration) the median rotation between simultaneous cam0 and cam1 images, and between
    cam0 and cam2, differs from the calibrated relative rotation by less than 0.5 deg
    (a camera with no image registered in the same frame as cam0 fails S2; added after the hands-on page's 20 s run
    registered no cam1 or no cam2 image at all, criterion otherwise unchanged)
 S3 (accounting) registered plus unregistered images equal the input images; the largest model holds at least half
    of the input images
Predictions (not checks): the largest model's ATE below 0.5 m; its sparse points' median distance to the survey
below 5 cm; the smoke run (60 s) makes one model.
SMOKE (--smoke): frames at 2 Hz for 60 s from 30 s after the start (120 frames, 360 images). Full: one frame every 2 s
over the walk (about 1,020 images). The full run was first started at 1 Hz and stopped during feature extraction,
before any score: the smoke run's database (1.65 MB per image) put a 1 Hz run past the disk budget of this lab.
A frame is kept only if all three cameras have an image within 10 ms of cam0's (the smoke run lost one frame so).
"""
import io, json, shutil, sys, time
from pathlib import Path
import numpy as np
import pycolmap
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from recon3d import spires as SP
from recon3d.camera import Fisheye
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord
from labs.ch32.mvg import Images, rot_err

KEY = "kb04"; THREADS = int(__import__("os").environ.get("SFM_THREADS", "10"))
CAMS = [Fisheye.from_yaml(SP.ROOT / f"calibration/cam{c}.yaml") for c in range(3)]
T_CAM_BASE = [T @ np.linalg.inv(SP.T_BASE_LIDAR) for T in SP.T_CAM_LIDAR]          # base -> camera


def umeyama(src, dst, scale):
    """dst ~ s R src + t (Umeyama 1991). Returns s, R, t."""
    ms, md = src.mean(0), dst.mean(0); X, Y = src - ms, dst - md
    U, D, Vt = np.linalg.svd(Y.T @ X / len(src)); S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt; s = float(np.trace(np.diag(D) @ S) / X.var(0).sum()) if scale else 1.0
    return s, R, md - s * R @ ms


def ate(t, P, scale, body=(0, 0, 0)):
    """RMS position error of positions P at times t against the reference, after alignment. P are positions of the point
    `body` of the rig, given in the frame of its base (the base itself by default)."""
    ts, T = SP.tum(SP.seq_dir(KEY) / "processed/trajectory/gt-tum.txt"); G = SP.interp(ts, T, t); G = G[:, :3, 3] + G[:, :3, :3] @ np.array(body, float)
    ok = np.isfinite(G[:, 0]); s, R, tt = umeyama(P[ok], G[ok], scale); e = G[ok] - (s * P[ok] @ R.T + tt)
    return dict(ate_m=float(np.sqrt((e ** 2).sum(1).mean())), poses=int(ok.sum()), scale=s), (s, R, tt)


def frames(img, smoke):
    t0 = img.t[0][0]
    ts = np.arange(t0 + 30, t0 + 90, 0.5) if smoke else np.arange(t0 + 1, img.t[0][-1] - 1, 2.0)
    out = []
    for t in ts:
        i0 = img.nearest(0, t); t_ = img.t[0][i0]; idx = [i0] + [img.nearest(c, t_) for c in (1, 2)]
        if all(abs(img.t[c][i] - t_) < 0.01 for c, i in enumerate(idx)):
            out.append((float(t_), idx))
    return out


def build(out, img, fr, pp_offset=0.0):
    """pp_offset (px) is added to both principal point coordinates before COLMAP sees them. 0.0 passes Kalibr's values
    unchanged, as every published record of this chapter did; COLMAP's documentation asks for 0.5 (diag_half_pixel.py)."""
    imdir = out / "images"; imdir.mkdir(parents=True, exist_ok=True); names = [[], [], []]
    for k, (t, idx) in enumerate(fr):
        for c, i in enumerate(idx):
            n = f"{k:05d}_c{c}.jpg"; names[c].append(n)
            if not (imdir / n).exists():
                (imdir / n).write_bytes(img.z.read(img.names[c][i]))
    db = out / "database.db"
    if db.exists():
        db.unlink()
    eo = pycolmap.FeatureExtractionOptions(); eo.sift.max_num_features = 8192; eo.num_threads = THREADS
    for c in range(3):
        ro = pycolmap.ImageReaderOptions(); ro.camera_model = "OPENCV_FISHEYE"
        ro.camera_params = ",".join(str(v) for v in [CAMS[c].fx, CAMS[c].fy, CAMS[c].cx + pp_offset, CAMS[c].cy + pp_offset, *CAMS[c].k])
        pycolmap.extract_features(db, imdir, image_names=names[c], camera_mode=pycolmap.CameraMode.SINGLE,
                                  reader_options=ro, extraction_options=eo, device=pycolmap.Device.cpu)
    mo = pycolmap.FeatureMatchingOptions(); mo.num_threads = THREADS
    po = pycolmap.SequentialPairingOptions(); po.overlap = 15; po.quadratic_overlap = True; po.loop_detection = False
    pycolmap.match_sequential(db, matching_options=mo, pairing_options=po, device=pycolmap.Device.cpu)
    io_ = pycolmap.IncrementalPipelineOptions(); io_.num_threads = THREADS; io_.random_seed = 33
    io_.ba_refine_focal_length = False; io_.ba_refine_principal_point = False; io_.ba_refine_extra_params = False
    io_.mapper.abs_pose_refine_focal_length = False; io_.mapper.abs_pose_refine_extra_params = False; io_.mapper.random_seed = 33
    sp = out / "sparse"; sp.mkdir(exist_ok=True)
    return pycolmap.incremental_mapping(db, imdir, sp, io_)


def evaluate(models, fr, n_images, survey_tree):
    res = dict(models=[(int(k), int(m.num_reg_images())) for k, m in models.items()])
    reg = sum(m.num_reg_images() for m in models.values())
    big = max(models.values(), key=lambda m: m.num_reg_images())
    S3 = dict(input=n_images, registered_all_models=int(reg), largest=int(big.num_reg_images()))
    S3["PASS"] = bool(reg <= n_images and big.num_reg_images() >= n_images / 2)
    pose = {}                                                                    # (frame, cam) -> T_sfm_cam
    for im in big.images.values():
        if im.has_pose:
            k, c = int(im.name[:5]), int(im.name[7]); cf = im.cam_from_world; cf = cf() if callable(cf) else cf; pose[(k, c)] = np.linalg.inv(np.vstack([cf.matrix(), [0, 0, 0, 1]]))
    ks = sorted(k for (k, c) in pose if c == 0)
    t = np.array([fr[k][0] for k in ks]); Tc = np.array([pose[(k, 0)] for k in ks])
    # cam0's centres are fitted to cam0's centres: the lever arm to the base is in metres and the model is not (diag_lever.py)
    traj, (s, R, tt) = ate(t, Tc[:, :3, 3], True, np.linalg.inv(T_CAM_BASE[0])[:3, 3])
    Pb = s * Tc[:, :3, 3] @ R.T + tt + (R @ Tc[:, :3, :3]) @ T_CAM_BASE[0][:3, 3]
    rig = {}
    for c in (1, 2):
        Rc = SP.T_CAM_LIDAR[c][:3, :3] @ SP.T_CAM_LIDAR[0][:3, :3].T              # calibrated cam0 -> camc
        Bc = np.linalg.norm((SP.T_CAM_LIDAR[c] @ np.linalg.inv(SP.T_CAM_LIDAR[0]))[:3, 3])
        e, b = [], []
        for k in ks:
            if (k, c) in pose:
                Rs = np.linalg.inv(pose[(k, c)])[:3, :3] @ pose[(k, 0)][:3, :3]
                e.append(rot_err(Rs, Rc)); b.append(s * np.linalg.norm(pose[(k, c)][:3, 3] - pose[(k, 0)][:3, 3]))
        rig[f"cam0-cam{c}"] = dict(frames=len(e), rot_err_median=float(np.median(e)) if e else None,
                                   baseline_mm_median=1e3 * float(np.median(b)) if b else None, baseline_calibrated_mm=1e3 * float(Bc))
    # a camera with no frame registered together with cam0 cannot pass (first seen on the hands-on page's 20 s run)
    S2 = dict(rig, PASS=bool(all(v["frames"] > 0 and v["rot_err_median"] < 0.5 for v in rig.values())))
    X = np.array([p.xyz for p in big.points3D.values()]); Xw = s * X @ R.T + tt; d = survey_tree.query(Xw, k=1, distance_upper_bound=5.0)[0]
    pts = dict(points=int(len(X)), median_m=float(np.median(d)), within_5cm=float(np.mean(d < 0.05)), within_10cm=float(np.mean(d < 0.10)),
               beyond_5m=float(np.mean(~np.isfinite(d))))
    return res, S2, S3, traj, pts, dict(ks=ks, t=t.tolist(), P_aligned=Pb.tolist())


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True)
    with RunRecord(out, dict(smoke=smoke, overlap=15, max_features=8192, threads=THREADS, seed=33), [SP.tls_path(KEY)]) as rec:
        tc, Tc = SP.tum(SP.seq_dir(KEY) / "processed/trajectory/colmap-tum.txt")
        S1, _ = ate(tc, Tc[:, :3, 3], False); S1["PASS"] = bool(abs(S1["ate_m"] - 0.07) <= 0.01); print("S1", S1, flush=True)
        img = Images(); fr = frames(img, smoke); t0 = time.time()
        models = build(out, img, fr); t_sfm = time.time() - t0; print("sfm", round(t_sfm), "s", flush=True)
        G = xyz(read_pcd(SP.tls_path(KEY))).astype(np.float64); tree = cKDTree(G); del G
        res, S2, S3, traj, pts, track = evaluate(models, fr, 3 * len(fr), tree)
        res.update(S1=S1, S2=S2, S3=S3, trajectory=traj, points=pts, frames=len(fr), sfm_seconds=t_sfm,
                   PASS=bool(S1["PASS"] and S2["PASS"] and S3["PASS"]))
        (out / "sfm.json").write_text(json.dumps(res, indent=1)); (out / "track.json").write_text(json.dumps(track))
        for k in ("models", "S1", "S2", "S3", "trajectory", "points", "PASS"):
            print(k, res[k], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
