"""Chapter 32: two-view geometry on the fisheye images of Keble College 04, written out in NumPy.

    python -W error -m labs.ch32.mvg OUT_DIR [--smoke]

Everything works on bearing vectors (unit rays from Fisheye.unproject), so the equidistant fisheye needs no
undistortion: the epipolar constraint b2^T E b1 = 0 holds for rays, not pixels.

Pieces: SIFT keypoints (pycolmap's extractor), mutual nearest-neighbour matching with Lowe's ratio test, the
eight-point algorithm on bearings with the singular values of E forced to (1, 1, 0), RANSAC with an angular epipolar
error, decomposition of E into the four (R, t) and the cheirality test, linear triangulation (DLT on bearings),
and PnP by a linear DLT on bearings inside RANSAC followed by Gauss-Newton on the angular error.

The camera pose at time t is T_world_cam = T_world_base(t) T_base_lidar T_cam_lidar^-1, with the reference trajectory
and the published extrinsics (Chapter 9). The reference is used only to score, except in M3 and M4 where it supplies
the two poses that make triangulation metric, as the outline of Section 32.3 asks.

Answerability, before the first run. One pixel at the centre of a 698 px focal length is 0.082 deg. With a few
hundred inlier matches spread over a fisheye image, the rotation of a two-view estimate is good to a few hundredths
of a degree in theory; the reference relative rotation over 0.5 s is good to about 0.1-0.2 deg (Chapter 27 measured
0.17 deg per axis between sweeps). A check at 0.5 deg is therefore answerable and would catch a wrong frame
convention (90 deg) or a wrong camera model (degrees). Depth: a 0.5 m baseline and 20 m depth give a triangulation
angle of 1.4 deg, so 0.1 deg of ray error is 7 % of depth; the depth check is made on points with an angle above
2 deg, where the expected error is under 5 %.

Checks, written before the first run:
 M1 (known answer, constructed) a synthetic scene (200 points, known R, t, 30 % outlier matches, no noise): the
    eight-point RANSAC returns R within 1e-6 deg and the direction of t within 1e-6 deg; DLT triangulation returns
    the points to 1e-9 m; PnP returns the pose to 1e-6 m and 1e-6 deg
 M2 (independent: the reference trajectory) over the image pairs, cam0 at t and t + 0.5 s: the median rotation
    error of our E against the reference relative rotation is below 0.5 deg, and the median angle between our
    translation direction and the reference's is below 5 deg; pycolmap's estimate_relative_pose (LO-RANSAC, a
    second implementation) is reported beside it
 M3 (independent instrument: the LiDAR) points triangulated from the pair with reference poses, with a triangulation
    angle above 2 deg, against the LiDAR return projected within 1.5 px of the same pixel in the first image: the
    median of |d_tri - d_lidar| / d_lidar over all pairs is below 5 %
 M4 (independent: the reference trajectory) PnP of cam0 at t + 1.0 s against the points of M3: the median position
    error is below 10 cm and the median rotation error below 0.5 deg
Reported, not checked: across cameras at one instant, the epipolar error of matches in the overlap of cam0 with cam1
and cam2 under the calibrated E; RANSAC draws until the first all-inlier sample against 1/w^8.
SMOKE (--smoke): 3 pairs. Full: 60 pairs spread over the walk.
History: the first smoke run stopped at its second pair, where PnP RANSAC found no sample that explained six points
(it crashed on an empty inlier set). Before any check was computed, a PnP failure was defined as an infinite error,
so that it counts against M4's median instead of dropping out of it. The cause test of M4 (diag_m4.py) then crashed
on a refitted PnP pose that explained no point; such a pose is now a failure too, and the smoke was run again.
The smoke run failed M4 (rotation median 0.57 deg over 3 pairs, one PnP failed outright; position 8.1 cm passed);
M1, M2 (0.18 deg, 0.20 deg) and M3 (3.3 %) passed. diag_m4.py tested three causes on 10 pairs, each rule written
before its run: the triangulated points' error (H1, refuted), our PnP against COLMAP's (H2, refuted as written: our
median there was 0.27 deg, not above 0.4 deg), and our 2 px PnP threshold (H3, supported: with 12 px, otherwise
unchanged, our PnP failed on 0 of 5 pairs against 2 of 5, median 0.11 deg and 1.9 cm). At 7 m, the centimetre errors
of triangulated points put their projections 2-4 px from the features even at the true pose, so a 2 px consensus
finds too few. PnP now uses 12 px (THR_PNP), E keeps 2 px; M4's criterion is unchanged and the smoke was run again.
"""
import io, json, re, sys, time, zipfile
from pathlib import Path
import numpy as np
import pycolmap
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from recon3d import spires as SP
from recon3d.camera import Fisheye
from recon3d.pcd import xyz
from recon3d.runrec import RunRecord
from labs.ch32.geom import (THR, THR_PNP, match, skew, essential_8pt, epi_err, ransac_E, triangulate, decompose_E,
                             pnp_dlt, ang_res, pnp_refine, ransac_pnp, rot_err, dir_err, synthetic)

KEY = "kb04"; GAP = 0.5; PNP_GAP = 1.0
CAMS = [Fisheye.from_yaml(SP.ROOT / f"calibration/cam{c}.yaml") for c in range(3)]


# ---------------------------------------------------------------- data
class Images:
    """The three cameras' JPEGs, read from raw/images.zip without extracting it."""

    def __init__(self, key=KEY):
        self.z = zipfile.ZipFile(SP.seq_dir(key) / "raw/images.zip"); self.names, self.t = [], []
        for c in range(3):
            n = sorted(x for x in self.z.namelist() if x.startswith(f"cam{c}/") and x.endswith(".jpg"))
            self.names.append(n); self.t.append(np.array([float(re.search(r"(\d+\.\d+)\.jpg$", x).group(1)) for x in n]))

    def nearest(self, c, t):
        return int(np.argmin(np.abs(self.t[c] - t)))

    def gray(self, c, i):
        return np.asarray(Image.open(io.BytesIO(self.z.read(self.names[c][i]))).convert("L"))

    def rgb(self, c, i):
        return np.asarray(Image.open(io.BytesIO(self.z.read(self.names[c][i]))).convert("RGB"))


_REF = None


def reference():
    global _REF
    if _REF is None:
        _REF = SP.tum(SP.seq_dir(KEY) / "processed/trajectory/gt-tum.txt")
    return _REF


def cam_pose(c, t):
    """T_world_cam at time t (NaN where the reference has no pose)."""
    ts, T = reference()
    return SP.interp(ts, T, [t])[0] @ SP.T_BASE_LIDAR @ np.linalg.inv(SP.T_CAM_LIDAR[c])


# ---------------------------------------------------------------- features and matches
_FE = None


def features(g, n=8000):
    """SIFT keypoints (N, 2) in pixels and L2-normalised descriptors (N, 128) of a uint8 grey image."""
    global _FE
    if _FE is None:
        o = pycolmap.FeatureExtractionOptions(); o.sift.max_num_features = n; o.num_threads = 4
        _FE = pycolmap.FeatureExtractor.create(o, pycolmap.Device.cpu)
    kp, d = _FE.extract_from_uint8_array(np.ascontiguousarray(g))
    kp = np.array([(k.x, k.y) for k in kp], np.float64).reshape(-1, 2)
    d = np.asarray(d.data, np.float32); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    return kp, d


def pnp_colmap(uv, X, cam, seed=32):
    """COLMAP's P3P in LO-RANSAC plus non-linear refinement (pixels of a fisheye image): cam_from_world or None."""
    c = pycolmap.Camera(model="OPENCV_FISHEYE", width=1440, height=1080, params=[cam.fx, cam.fy, cam.cx, cam.cy, *cam.k])
    o = pycolmap.AbsolutePoseEstimationOptions(); o.ransac.random_seed = seed
    r = pycolmap.estimate_and_refine_absolute_pose(np.asarray(uv, np.float64), np.asarray(X, np.float64), c, o)
    return None if r is None else (r["cam_from_world"].matrix(), np.asarray(r["inlier_mask"]))


# ---------------------------------------------------------------- LiDAR depth in an image
_SW = None


def lidar_in_camera(c, t_img, Tw_c):
    """De-skewed returns of the sweep nearest t_img, in camera c at time t_img: pixels (N, 2) and depth |P| (N,)."""
    global _SW
    if _SW is None:
        _SW = SP.Sweeps(KEY)
    ts, T = reference(); i = int(np.argmin(np.abs(_SW.t - t_img))); a = _SW[i]
    d = SP.deskew(a, ts, T); P = (d["p"] - Tw_c[:3, 3]) @ Tw_c[:3, :3]
    P = P[P[:, 2] > 0.2]; uv = CAMS[c].project(P)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < 1440) & (uv[:, 1] >= 0) & (uv[:, 1] < 1080)
    return uv[ok], np.linalg.norm(P[ok], axis=1)


# ---------------------------------------------------------------- one pair, end to end
def pair(img, t, rng):
    i1, i2, i3 = img.nearest(0, t), img.nearest(0, t + GAP), img.nearest(0, t + PNP_GAP)
    t1, t2, t3 = img.t[0][i1], img.t[0][i2], img.t[0][i3]
    W1, W2, W3 = cam_pose(0, t1), cam_pose(0, t2), cam_pose(0, t3)
    if not (np.isfinite(W1).all() and np.isfinite(W2).all() and np.isfinite(W3).all()):
        return None
    k1, d1 = features(img.gray(0, i1)); k2, d2 = features(img.gray(0, i2)); m = match(d1, d2)
    b1, b2 = CAMS[0].unproject(k1[m[:, 0]]), CAMS[0].unproject(k2[m[:, 1]])
    Trel = np.linalg.inv(W2) @ W1                                    # x2 = R x1 + t (reference)
    E, inl, first = ransac_E(b1, b2, rng); R, tt = decompose_E(E, b1[inl], b2[inl])
    row = dict(t=float(t1 - img.t[0][0]), matches=int(len(m)), inliers=int(inl.sum()), first_clean_draw=first,
               baseline_m=float(np.linalg.norm(Trel[:3, 3])), rot_ref_deg=rot_err(np.eye(3), Trel[:3, :3]),
               rot_err=rot_err(R, Trel[:3, :3]), dir_err=dir_err(tt, Trel[:3, 3]))
    cam = pycolmap.Camera(model="OPENCV_FISHEYE", width=1440, height=1080,
                          params=[CAMS[0].fx, CAMS[0].fy, CAMS[0].cx, CAMS[0].cy, *CAMS[0].k])
    o = pycolmap.RANSACOptions(); o.max_error = 2.0
    pc = pycolmap.estimate_relative_pose(cam, k1[m[:, 0]].astype(np.float64), cam, k2[m[:, 1]].astype(np.float64), o)
    if pc is not None:
        P2 = pc["cam2_from_cam1"].matrix(); row.update(colmap_rot_err=rot_err(P2[:3, :3], Trel[:3, :3]),
                                                     colmap_dir_err=dir_err(P2[:3, 3], Trel[:3, 3]), ours_vs_colmap_rot=rot_err(R, P2[:3, :3]))
    # M3: triangulate the inliers with the reference poses, compare with LiDAR depth at the same pixels
    C1, C2 = np.linalg.inv(W1), np.linalg.inv(W2)
    X = triangulate(C1, C2, b1[inl], b2[inl])
    r1 = X - W1[:3, 3]; r2 = X - W2[:3, 3]
    ang = np.degrees(np.arccos(np.clip(np.sum(r1 * r2, 1) / np.linalg.norm(r1, axis=1) / np.linalg.norm(r2, axis=1), -1, 1)))
    front = (np.sum((X @ C1[:3, :3].T + C1[:3, 3]) * b1[inl], 1) > 0)
    uvL, dL = lidar_in_camera(0, t1, W1); dist, j = cKDTree(uvL).query(k1[m[inl, 0]], k=1)
    dT = np.linalg.norm(r1, axis=1); use = front & (ang > 2) & (dist < 1.5)
    rel = np.abs(dT[use] - dL[j[use]]) / dL[j[use]]
    row.update(tri_points=int(front.sum()), tri_compared=int(use.sum()), tri_rel_err=rel.tolist(), tri_angle_deg=ang[use].tolist(), tri_depth=dL[j[use]].tolist())
    # M4: PnP of the third image against the triangulated points (angle > 2 deg, in front)
    good = front & (ang > 2)
    k3, d3 = features(img.gray(0, i3)); m3 = match(d1[m[inl, 0]][good], d3) if good.sum() >= 12 else np.zeros((0, 2), int)
    if len(m3) >= 12:
        Xg, b3 = X[good][m3[:, 0]], CAMS[0].unproject(k3[m3[:, 1]])
        Tc, inl3 = ransac_pnp(Xg, b3, rng)
    if len(m3) < 12 or Tc is None:                            # a failure counts as an infinite error in M4
        row.update(pnp_matches=int(len(m3)), pnp_inliers=0, pnp_pos_err=float("inf"), pnp_rot_err=float("inf"))
    else:
        Wc = np.linalg.inv(Tc)
        row.update(pnp_matches=int(len(m3)), pnp_inliers=int(inl3.sum()), pnp_pos_err=float(np.linalg.norm(Wc[:3, 3] - W3[:3, 3])),
                   pnp_rot_err=rot_err(Wc[:3, :3], W3[:3, :3]))
    return row


def cross_camera(img, t):
    """Matches between cam0 and cam1 / cam2 at one instant, scored with the calibrated E (no motion)."""
    out = {}
    i0 = img.nearest(0, t); k0, d0 = features(img.gray(0, i0)); b0 = None
    for c in (1, 2):
        ic = img.nearest(c, img.t[0][i0]); kc, dc = features(img.gray(c, ic)); m = match(d0, dc)
        T = SP.T_CAM_LIDAR[c] @ np.linalg.inv(SP.T_CAM_LIDAR[0])          # x_c = R x_0 + t
        E = skew(T[:3, 3]) @ T[:3, :3]
        b0, bc = CAMS[0].unproject(k0[m[:, 0]]), CAMS[c].unproject(kc[m[:, 1]])
        e = np.degrees(epi_err(E, b0, bc)) * 698 / 57.2958                 # in pixels at the image centre
        rot = np.degrees(np.arccos(np.clip(np.sum((b0 @ T[:3, :3].T) * bc, 1), -1, 1))) * 698 / 57.2958
        out[f"cam0-cam{c}"] = dict(dt_ms=float(1e3 * (img.t[c][ic] - img.t[0][i0])), matches=int(len(m)),
                                   epi_px_median=float(np.median(e)) if len(e) else None,
                                   within_2px=float(np.mean(e < 2)) if len(e) else None,
                                   rotation_only_px_median=float(np.median(rot)) if len(rot) else None)
    return out


# ---------------------------------------------------------------- M1: synthetic known answer
def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True)
    n = 3 if smoke else 60
    with RunRecord(out, dict(n=n, gap=GAP, pnp_gap=PNP_GAP, thr_rad=THR), []) as rec:
        rng = np.random.default_rng(32); M1 = synthetic(rng); print("M1", M1, flush=True)
        img = Images(); ts, _ = reference(); t0, t1 = img.t[0][0] + 20, img.t[0][-1] - 5
        rows = []
        for t in np.linspace(t0, t1, n):
            t0_ = time.time(); r = pair(img, t, rng)
            if r is not None:
                rows.append(r); print(f"{r['t']:7.1f}s matches {r['matches']} inl {r['inliers']} rot {r['rot_err']:.3f} dir {r['dir_err']:.2f} "
                                      f"colmap {r.get('colmap_rot_err', float('nan')):.3f} tri {len(r['tri_rel_err'])} pnp {r.get('pnp_pos_err', float('nan')):.3f} "
                                      f"{time.time() - t0_:.1f}s", flush=True)
        rot = np.array([r["rot_err"] for r in rows]); dr = np.array([r["dir_err"] for r in rows])
        M2 = dict(pairs=len(rows), rot_median=float(np.median(rot)), dir_median=float(np.median(dr)),
                  colmap_rot_median=float(np.median([r["colmap_rot_err"] for r in rows if "colmap_rot_err" in r])),
                  colmap_dir_median=float(np.median([r["colmap_dir_err"] for r in rows if "colmap_dir_err" in r])),
                  ours_vs_colmap_median=float(np.median([r["ours_vs_colmap_rot"] for r in rows if "ours_vs_colmap_rot" in r])))
        M2["PASS"] = bool(M2["rot_median"] < 0.5 and M2["dir_median"] < 5)
        rel = np.concatenate([r["tri_rel_err"] for r in rows]); M3 = dict(points=int(len(rel)), median_rel=float(np.median(rel)),
                                                                         p90_rel=float(np.quantile(rel, 0.9)), PASS=bool(np.median(rel) < 0.05))
        pe = [r["pnp_pos_err"] for r in rows if "pnp_pos_err" in r]; pr = [r["pnp_rot_err"] for r in rows if "pnp_rot_err" in r]
        M4 = dict(pairs=len(pe), pos_median=float(np.median(pe)), rot_median=float(np.median(pr)),
                  PASS=bool(len(pe) and np.median(pe) < 0.10 and np.median(pr) < 0.5))
        X = [cross_camera(img, t) for t in np.linspace(t0, t1, 3 if smoke else 12)]
        fc = [r["first_clean_draw"] for r in rows if r["first_clean_draw"]]; w = np.array([r["inliers"] / r["matches"] for r in rows])
        R5 = dict(first_clean_draw_mean=float(np.mean(fc)), predicted_mean=float(np.mean(1 / w ** 8)), inlier_ratio_median=float(np.median(w)))
        res = dict(M1=M1, M2=M2, M3=M3, M4=M4, cross=X, ransac=R5, rows=rows)
        res["PASS"] = bool(M1["PASS"] and M2["PASS"] and M3["PASS"] and M4["PASS"])
        (out / "mvg.json").write_text(json.dumps(res, indent=1))
        for k in ("M1", "M2", "M3", "M4"):
            print(k, {a: b for a, b in res[k].items()}, flush=True)
        print("cross", X, "\nransac", R5, "\nPASS", res["PASS"])


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
