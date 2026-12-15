"""Diagnostic for the Chapter 9 smoke failure of P0, on the smoke images (4 per camera).

    python -m labs.ch09.diag_p0 OUT_DIR

Tests two causes. (a) the projection is wrong: then the score at the published calibration is no lower than at
nearby rotations, and returns spill onto the sky. (b) P0's null is wrong: the image-wide mean of the distance map
counts sky and lawn, while edge returns land on textured walls. The local null is the mean of the distance map within
25 px of the projected returns. Writes diag_p0.json and dense_cam{c}.webp (all returns of one image, by range).
"""
import io, json, sys, zipfile
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation
from recon3d.camera import Fisheye
from recon3d.spires import ROOT, Sweeps, T_BASE_LIDAR, T_CAM_LIDAR, interp, seq_dir, tum
from labs.ch09.project import CAP, distance_map, score, world_returns


def main(out):
    from PIL import Image
    out = Path(out); out.mkdir(parents=True, exist_ok=True); seq = seq_dir("kb04"); ts, T = tum(seq / "processed/trajectory/gt-tum.txt")
    z = zipfile.ZipFile(seq / "raw/images.zip"); names = sorted(n for n in z.namelist() if n.endswith(".jpg")); S = Sweeps("kb04"); res = {}
    for c in range(3):
        cam = Fisheye.from_yaml(ROOT / f"calibration/cam{c}.yaml"); T_cl = T_CAM_LIDAR[c] @ np.linalg.inv(T_BASE_LIDAR)
        mine = [n for n in names if n.startswith(f"cam{c}/")]; tim = np.array([float(Path(n).stem) for n in mine])
        mine = [n for n, t in zip(mine, tim) if ts[0] + 1 < t < ts[-1] - 1]; pick = [mine[i] for i in np.linspace(0, len(mine) - 1, 4).astype(int)]
        rows = []
        for n in pick:
            ti = float(Path(n).stem); Tc = T_cl @ np.linalg.inv(interp(ts, T, [ti])[0])
            im = np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB"), dtype=np.float64) / 255; gray = im @ [0.299, 0.587, 0.114]
            D = distance_map(gray); row = {}
            pw, rr = world_returns(S, ts, T, ti); Pc = pw @ Tc[:3, :3].T + Tc[:3, 3]; Pc = Pc[Pc[:, 2] > 0.2]; uv = cam.project(Pc)
            ins = (uv[:, 0] >= 0) & (uv[:, 0] < cam.w) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.h)
            band = np.zeros(D.shape, bool); band[np.minimum(np.round(uv[ins, 1]).astype(int), cam.h - 1), np.minimum(np.round(uv[ins, 0]).astype(int), cam.w - 1)] = True
            band = ndimage.binary_dilation(band, iterations=25)
            row.update(nominal=score(D, uv), global_null=float(np.minimum(D, CAP).mean()), local_null=float(np.minimum(D, CAP)[band].mean()) if band.any() else None, n=int(ins.sum()), world=len(pw), front=len(Pc), t=ti)
            r3 = np.array([score(D, cam.project(Pc @ Rotation.from_rotvec(np.radians(3) * s * np.eye(3)[a]).as_matrix().T)) for a in range(3) for s in (-1, 1)])
            row["rot3deg"] = float(r3[np.isfinite(r3)].mean()) if np.isfinite(r3).any() else None
            # dense: all returns; sky = bright and smooth pixels in the top half
            pa, ra = world_returns(S, ts, T, ti, edges=False); Pa = pa @ Tc[:3, :3].T + Tc[:3, 3]; f = Pa[:, 2] > 0.2; Pa, ra = Pa[f], ra[f]
            ua = cam.project(Pa); ia = (ua[:, 0] >= 0) & (ua[:, 0] < cam.w) & (ua[:, 1] >= 0) & (ua[:, 1] < cam.h); ua, ra = ua[ia], ra[ia]
            g = ndimage.gaussian_gradient_magnitude(gray, 2)
            sky = (gray > np.percentile(gray, 90)) & (g < np.percentile(g, 30)); sky[cam.h // 2:] = False
            sky = ndimage.binary_erosion(sky, iterations=10)
            u, v = np.minimum(np.round(ua[:, 0]).astype(int), cam.w - 1), np.minimum(np.round(ua[:, 1]).astype(int), cam.h - 1)
            row.update(dense_n=int(len(ua)), sky_px_share=float(sky.mean()), returns_on_sky=int(sky[v, u].sum()))
            rows.append(row)
            if n == pick[1]:
                img = (im * 0.6 * 255).astype(np.uint8); from matplotlib import cm as mcm
                col = (mcm.viridis(np.clip((np.log(ra) - np.log(1.5)) / (np.log(60) - np.log(1.5)), 0, 1))[:, :3] * 255).astype(np.uint8)
                img[v, u] = col; img[sky & (np.indices(sky.shape).sum(0) % 8 == 0)] = [255, 0, 0]
                Image.fromarray(img).save(out / f"dense_cam{c}.webp", quality=85)
        res[f"cam{c}"] = rows
    (out / "diag_p0.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
