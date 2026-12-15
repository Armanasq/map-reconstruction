"""Figure 9.1: all LiDAR returns within 0.05 s of one cam1 image, projected with the published calibration and with
the camera turned 1 deg about its optical axis. A crop of the roof line, enlarged three times.

    python -m labs.ch09.figure OUT.webp

The image is the second of the smoke run's four cam1 images (labs/ch09/project.py --smoke).
"""
import io, sys, zipfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from recon3d.camera import Fisheye
from recon3d.spires import ROOT, Sweeps, T_BASE_LIDAR, T_CAM_LIDAR, interp, seq_dir, tum
from labs.ch09.project import world_returns

BOX = (740, 100, 1100, 330); Z = 3


def panel(im, cam, Pc, r):
    from matplotlib import cm as mcm
    uv = cam.project(Pc); x0, y0, x1, y1 = BOX
    out = np.repeat(np.repeat((im[y0:y1, x0:x1] * 0.75 * 255).astype(np.uint8), Z, 0), Z, 1)
    k = (uv[:, 0] >= x0) & (uv[:, 0] < x1) & (uv[:, 1] >= y0) & (uv[:, 1] < y1); uv, r = uv[k], r[k]
    col = (mcm.viridis(np.clip((np.log(r) - np.log(1.5)) / (np.log(60) - np.log(1.5)), 0, 1))[:, :3] * 255).astype(np.uint8)
    u = ((uv[:, 0] - x0) * Z).astype(int); v = ((uv[:, 1] - y0) * Z).astype(int)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            out[np.clip(v + dv, 0, out.shape[0] - 1), np.clip(u + du, 0, out.shape[1] - 1)] = col
    return out


def main(dst):
    from PIL import Image
    seq = seq_dir("kb04"); ts, T = tum(seq / "processed/trajectory/gt-tum.txt"); S = Sweeps("kb04")
    z = zipfile.ZipFile(seq / "raw/images.zip"); names = sorted(n for n in z.namelist() if n.startswith("cam1/") and n.endswith(".jpg"))
    names = [n for n in names if ts[0] + 1 < float(Path(n).stem) < ts[-1] - 1]; n = names[np.linspace(0, len(names) - 1, 4).astype(int)[1]]
    ti = float(Path(n).stem); cam = Fisheye.from_yaml(ROOT / "calibration/cam1.yaml")
    Tc = T_CAM_LIDAR[1] @ np.linalg.inv(T_BASE_LIDAR) @ np.linalg.inv(interp(ts, T, [ti])[0])
    pw, r = world_returns(S, ts, T, ti, edges=False); Pc = pw @ Tc[:3, :3].T + Tc[:3, 3]; f = Pc[:, 2] > 0.2; Pc, r = Pc[f], r[f]
    im = np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB"), dtype=np.float64) / 255
    a = panel(im, cam, Pc, r); b = panel(im, cam, Pc @ Rotation.from_rotvec([0, 0, np.radians(1.0)]).as_matrix().T, r)
    gap = np.full((a.shape[0], 12, 3), 255, np.uint8)
    Image.fromarray(np.hstack([a, gap, b])).save(dst, quality=80); print(dst, n)


if __name__ == "__main__":
    main(sys.argv[1])
