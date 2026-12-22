"""Chapter 9 lab: project de-skewed LiDAR returns into the three cameras of Keble College 04 and measure how far their
depth edges land from the image edges.

    python -m labs.ch09.project OUT_DIR [--smoke]

Inputs: raw/lidar-clouds.zip, raw/images.zip, the reference trajectory, calibration/cam{0,1,2}.yaml (intrinsics) and
T_cam_lidar of the official sensor.yaml (recon3d.spires.T_CAM_LIDAR). For an image taken at t_i, the returns of the
nearest sweeps with |t - t_i| <= 0.05 s are de-skewed into the world with the pose at their own timestamps, then moved
into the camera with the pose at t_i:  P_c = T_cam_lidar T_base_lidar^-1 T_world_base(t_i)^-1 p_world.

LiDAR depth edges: within a ring, sorted by azimuth, a return whose neighbour (gap < 1 deg) is farther by more than
max(0.3 m, 0.1 r) is a foreground edge. Identical dual-return copies are dropped first. Returns 1.5-30 m only.
Image edges: Canny (sigma 2, quantile thresholds 0.8 and 0.9). Score of one image: the mean distance, in pixels,
from each projected edge return to the nearest image edge, capped at 15 px.

Perturbations: the camera rotation is turned by -1 to +1 deg about each camera axis in turn (x right, y down, z along
the optical axis), and the camera pose time t_i is shifted by -60 to +60 ms. Both scans start from the published
calibration. 200 bootstrap resamples of the images give each minimum's 95 % interval.

Checks, written before running:
 P0 (instrument) the score with the published calibration is below half the score of the same returns placed at
    random inside their image (the mean of the distance map over the image), on every camera.
 P1 (answerability) the score at +-1 deg exceeds the score at 0 by more than 3 bootstrap standard errors, on every
    axis and camera. Without this, P2 could pass by insensitivity.
 P2 (rotation) on every camera and axis the minimum of the rotation scan lies within 0.25 deg of the published value
    (3 px at the image centre).
 P3 (time) on every camera the minimum of the time scan lies within 10 ms of the image timestamp.
Writes project.json and overlay.webp (one cam0 image with the projected edge returns coloured by range).
SMOKE (--smoke): 4 images per camera.

History. The smoke run failed P0 on all three cameras (score 7.8, 6.0 and 5.9 px against image means of 11.0, 9.8 and
10.5). labs/ch09/diag_p0.py tested two causes on the same images. The projection is not grossly wrong: dense returns
stop at roof lines and building corners, and a 3 deg rotation raises the score on all 11 images that have edge returns.
P0's null is: the image-wide mean counts sky and lawn, 10-11 px, while the returns land on textured walls, where the
mean within 25 px of them is 5-8 px. The score is below that local null on 8 of 11 images (cam0: 1 of 3). P0 stays as written and
failed; the local null is reported. The full run was set to 120 images per camera, not 60, before it ran: the smoke
bootstrap intervals, scaled by sqrt(n), gave 95 % widths up to 0.41 deg and 25 ms at 60 images, too wide for P2 and P3.
"""
import io, json, os, sys, zipfile
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation
from recon3d.camera import Fisheye
from recon3d.pcd import xyz
from recon3d.spires import ROOT, Sweeps, T_BASE_LIDAR, T_CAM_LIDAR, dual_duplicate_mask, interp, seq_dir, tum
from recon3d.runrec import RunRecord

CAP = 15.0; TURN = os.environ.get("CH09_TURN") == "1"           # 1: with the firing delay in the azimuths (diag_groups.py)
ANG = np.round(np.arange(-1.0, 1.0001, 0.05), 3)
DT = np.round(np.arange(-0.060, 0.0601, 0.002), 3)


def edge_returns(a):
    """Foreground depth-edge returns of one sweep: (index into the sweep, range)."""
    p = xyz(a); r = np.linalg.norm(p, axis=1); ring = a["ring"].astype(np.int64)
    az = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360
    ok = np.isfinite(r) & (r >= 1.5) & (r <= 30) & ~dual_duplicate_mask(a)
    idx = np.nonzero(ok)[0]; o = idx[np.lexsort((az[idx], ring[idx]))]
    same = (ring[o][1:] == ring[o][:-1]) & (np.diff(az[o]) < 1.0)
    jump = lambda near, far: far - near > np.maximum(0.3, 0.1 * near)
    e = np.zeros(len(o), bool)
    e[:-1] |= same & jump(r[o][:-1], r[o][1:]); e[1:] |= same & jump(r[o][1:], r[o][:-1])
    return o[e], r[o[e]]


def world_returns(S, ts, T, ti, edges=True):
    """De-skewed world points (and ranges) of the returns within 0.05 s of ti, from the three nearest sweeps."""
    pw, rr = [], []
    for j in np.argsort(np.abs(S.t - ti))[:3]:
        a = S[int(j)]
        if edges:
            e, r = edge_returns(a)
        else:
            r = np.linalg.norm(xyz(a), axis=1); e = np.nonzero(np.isfinite(r) & (r >= 1.5) & (r <= 60))[0]; r = r[e]
        t = a["timestamp"][e].astype(np.float64); k = np.abs(t - ti) <= 0.05; e, r, t = e[k], r[k], t[k]
        G = interp(ts, T, t) @ T_BASE_LIDAR; p = xyz(a)[e]
        if TURN:
            from labs.ch09.diag_groups import turned
            p = turned(p, a["ring"][e].astype(int))
        w = np.einsum("nij,nj->ni", G[:, :3, :3], p) + G[:, :3, 3]; ok = np.isfinite(w[:, 0])
        pw.append(w[ok]); rr.append(r[ok])
    return np.concatenate(pw), np.concatenate(rr)


def distance_map(gray):
    from skimage.feature import canny
    e = canny(gray, sigma=2.0, low_threshold=0.8, high_threshold=0.9, use_quantiles=True)
    return ndimage.distance_transform_edt(~e)


def score(D, uv):
    """Mean capped distance at projected pixels inside the image; NaN if fewer than 50 land."""
    h, w = D.shape; u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return float(np.minimum(D[v[ok], u[ok]], CAP).mean()) if ok.sum() >= 50 else np.nan


def main(out, smoke):
    from PIL import Image
    out = Path(out) / ("smoke" if smoke else "full"); seq = seq_dir("kb04"); N = 4 if smoke else 120
    tj = seq / "processed/trajectory/gt-tum.txt"
    with RunRecord(out, dict(images_per_camera=N, cap_px=CAP, ang=[ANG[0], ANG[-1], 0.05], dt=[DT[0], DT[-1], 0.002]),
                   [seq / "raw/images.zip", seq / "raw/lidar-clouds.zip", tj] + [ROOT / f"calibration/cam{c}.yaml" for c in range(3)]) as rec:
        z = zipfile.ZipFile(seq / "raw/images.zip"); names = sorted(n for n in z.namelist() if n.endswith(".jpg"))
        S = Sweeps("kb04"); ts, T = tum(tj); rng = np.random.default_rng(9)
        res = dict(cameras={}); fig = None
        for c in range(3):
            cam = Fisheye.from_yaml(ROOT / f"calibration/cam{c}.yaml"); T_cl = T_CAM_LIDAR[c] @ np.linalg.inv(T_BASE_LIDAR)
            mine = [n for n in names if n.startswith(f"cam{c}/")]
            tim = np.array([float(Path(n).stem) for n in mine]); inside = (tim > ts[0] + 1) & (tim < ts[-1] - 1)
            mine = [n for n, k in zip(mine, inside) if k]; pick = [mine[i] for i in np.linspace(0, len(mine) - 1, N).astype(int)]
            curves = dict(x=[], y=[], z=[], t=[]); nominal, randomised, local, npts, speed = [], [], [], [], []
            for n in pick:
                ti = float(Path(n).stem)
                pw, rr = world_returns(S, ts, T, ti)
                cam_at = lambda dt: T_cl @ np.linalg.inv(interp(ts, T, [ti + dt])[0])
                Tc = cam_at(0.0); Pc = pw @ Tc[:3, :3].T + Tc[:3, 3]; front = Pc[:, 2] > 0.2; Pc, pw_, rr_ = Pc[front], pw[front], rr[front]
                im = np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB"), dtype=np.float64) / 255
                D = distance_map(im @ [0.299, 0.587, 0.114])
                uv = cam.project(Pc); land = (uv[:, 0] >= 0) & (uv[:, 0] < cam.w) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.h)
                nominal.append(score(D, uv)); npts.append(int(land.sum()))
                randomised.append(float(np.minimum(D, CAP).mean()))
                band = np.zeros(D.shape, bool); band[np.minimum(np.round(uv[land, 1]).astype(int), cam.h - 1), np.minimum(np.round(uv[land, 0]).astype(int), cam.w - 1)] = True
                local.append(float(np.minimum(D, CAP)[ndimage.binary_dilation(band, iterations=25)].mean()) if band.any() else np.nan)
                for ax, name in enumerate("xyz"):
                    curves[name].append([score(D, cam.project(Pc @ Rotation.from_rotvec(np.radians(d) * np.eye(3)[ax]).as_matrix().T)) for d in ANG])
                curves["t"].append([score(D, cam.project(pw_ @ cam_at(d)[:3, :3].T + cam_at(d)[:3, 3])) for d in DT])
                Tb = interp(ts, T, [ti - 0.025, ti + 0.025]); speed.append(float(np.linalg.norm(Rotation.from_matrix(Tb[0, :3, :3].T @ Tb[1, :3, :3]).as_rotvec()) / 0.05))
                if c == 0 and n == pick[len(pick) // 2]:
                    fig = (im, uv[land], rr_[land])
            C = {k: np.array(v) for k, v in curves.items()}; good = np.all([np.isfinite(C[k]).all(1) for k in C], 0)
            C = {k: v[good] for k, v in C.items()}; m = len(C["x"])
            boot = rng.integers(0, m, (200, m)); cam_res = dict(images=len(pick), images_used=m, edge_returns_in_image_median=float(np.median(npts)),
                                                               angular_speed_rad_s_median=float(np.median(speed)))
            nom, rnd = np.array(nominal)[good], np.array(randomised)[good]
            cam_res["P0"] = dict(score_px=float(nom.mean()), random_px=float(rnd.mean()), local_null_px=float(np.array(local)[good].mean()),
                                 below_local_null=int((nom < np.array(local)[good]).sum()), PASS=bool(nom.mean() < 0.5 * rnd.mean()))
            P1, P2 = {}, {}
            for k, grid in (("x", ANG), ("y", ANG), ("z", ANG), ("t", DT)):
                curve = C[k].mean(0); bc = C[k][boot].mean(1); i0 = int(np.argmin(np.abs(grid)))
                amin = grid[np.argmin(bc, 1)]; best = float(grid[int(np.argmin(curve))])
                cam_res[k] = dict(curve=curve.tolist(), best=best, ci95=[float(np.percentile(amin, 2.5)), float(np.percentile(amin, 97.5))])
                if k != "t":
                    rise = [(bc[:, 0] - bc[:, i0]), (bc[:, -1] - bc[:, i0])]
                    P1[k] = dict(rise_px=[float(curve[0] - curve[i0]), float(curve[-1] - curve[i0])], se_px=[float(r.std()) for r in rise],
                                 PASS=bool(all(r.mean() > 3 * r.std() for r in rise)))
                    P2[k] = dict(best_deg=best, PASS=bool(abs(best) <= 0.25))
            cam_res["P1"] = dict(axes=P1, PASS=all(v["PASS"] for v in P1.values()))
            cam_res["P2"] = dict(axes=P2, PASS=all(v["PASS"] for v in P2.values()))
            cam_res["P3"] = dict(best_s=cam_res["t"]["best"], PASS=bool(abs(cam_res["t"]["best"]) <= 0.010))
            res["cameras"][f"cam{c}"] = cam_res
        res["grid_deg"] = ANG.tolist(); res["grid_dt_s"] = DT.tolist()
        for P in ("P0", "P1", "P2", "P3"):
            res[P] = all(v[P]["PASS"] for v in res["cameras"].values())
        res["PASS"] = all(res[P] for P in ("P0", "P1", "P2", "P3")); rec.extra["PASS"] = res["PASS"]
        (out / "project.json").write_text(json.dumps(res, indent=1))
        if fig:
            im, uv, r = fig; from matplotlib import cm as mcm
            img = (im * 0.6 * 255).astype(np.uint8); col = (mcm.viridis(np.clip((np.log(r) - np.log(1.5)) / (np.log(30) - np.log(1.5)), 0, 1))[:, :3] * 255).astype(np.uint8)
            u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
            for du in (-1, 0, 1):
                for dv in (-1, 0, 1):
                    uu, vv = np.clip(u + du, 0, im.shape[1] - 1), np.clip(v + dv, 0, im.shape[0] - 1); img[vv, uu] = col
            Image.fromarray(img).save(out / "overlay.webp", quality=82)
    summary = {k: v for k, v in res.items() if k not in ("cameras", "grid_deg", "grid_dt_s")}
    for c, v in res["cameras"].items():
        summary[c] = dict(P0=v["P0"], best={k: v[k]["best"] for k in "xyzt"}, ci={k: v[k]["ci95"] for k in "xyzt"},
                          P1={k: v["P1"]["axes"][k]["rise_px"] for k in "xyz"}, used=v["images_used"], pts=v["edge_returns_in_image_median"],
                          speed=v["angular_speed_rad_s_median"])
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
