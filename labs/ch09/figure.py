"""Figure 9.1: a chimney in one cam1 image, with all LiDAR returns within 0.05 s of it projected with the published
calibration and with the camera turned 1 deg about its optical axis.

    python -m labs.ch09.figure

The image is the second of the smoke run's four cam1 images (labs/ch09/project.py --smoke), the crop lies near its
upper left corner, where a turn about the optical axis moves a point furthest. The outline is drawn from the image
alone: it bounds the part that is nearly white and connected with the upper border. Writes
docs/assets/ch09/chimney{,-dark,-narrow,-narrow-dark}.webp and prints the lines for the page.
"""
import io, sys, zipfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation
from recon3d.camera import Fisheye
from recon3d.spires import ROOT, Sweeps, T_BASE_LIDAR, T_CAM_LIDAR, interp, seq_dir, tum
from labs.ch09.project import world_returns

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE / "docs/tools"))
import figures                                                         # noqa: E402

BOX = (40, 45, 220, 205)                                               # x0, y0, x1, y1 in pixels of the image
ALT = ("The same crop of a photograph twice: a dark chimney on a roof against a pale sky, its outline drawn in blue, crossed by rows of orange dots. "
       "With the published calibration the rows end at the outline on both sides of the chimney, and the highest row lies just under its top. "
       "With the camera turned by 1 degree every row lies higher and further to the right: the highest one floats above the chimney, the others stick out on its right side, and one runs on through the air over the roof.")


def load():
    from PIL import Image
    seq = seq_dir("kb04"); ts, T = tum(seq / "processed/trajectory/gt-tum.txt"); S = Sweeps("kb04")
    z = zipfile.ZipFile(seq / "raw/images.zip"); names = sorted(n for n in z.namelist() if n.startswith("cam1/") and n.endswith(".jpg"))
    names = [n for n in names if ts[0] + 1 < float(Path(n).stem) < ts[-1] - 1]; n = names[np.linspace(0, len(names) - 1, 4).astype(int)[1]]
    ti = float(Path(n).stem); cam = Fisheye.from_yaml(ROOT / "calibration/cam1.yaml")
    Tc = T_CAM_LIDAR[1] @ np.linalg.inv(T_BASE_LIDAR) @ np.linalg.inv(interp(ts, T, [ti])[0])
    pw, _ = world_returns(S, ts, T, ti, edges=False); Pc = pw @ Tc[:3, :3].T + Tc[:3, 3]
    return np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB")), cam, Pc[Pc[:, 2] > 0.2], n


def main():
    im, cam, Pc, name = load(); x0, y0, x1, y1 = BOX
    part, _ = ndimage.label(im.min(axis=2) > 200); sky = np.isin(part, np.setdiff1d(part[:3], 0))
    turned = Pc @ Rotation.from_rotvec([0, 0, np.radians(1.0)]).as_matrix().T
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 4.1)); at = []
    for a, P, title in ((ax[0], Pc, "published calibration"), (ax[1], turned, "camera turned by 1°")):
        uv = cam.project(P); at.append(uv); k = (uv[:, 0] > x0) & (uv[:, 0] < x1 - 1) & (uv[:, 1] > y0) & (uv[:, 1] < y1 - 1); u, v = np.round(uv[k]).astype(int).T
        print(f"{name}, {title}: {k.sum()} returns in the crop, {sky[v, u].sum()} of them on the sky", file=sys.stderr)
        a.imshow((im * 0.8).astype(np.uint8), interpolation="bicubic"); a.contour(sky.astype(float), [0.5], colors="#257de0", linewidths=1.6)
        a.scatter(*uv[k].T, s=17, color="#ff6a1f", lw=0); a.set(xlim=(x0, x1 - 1), ylim=(y1 - 1, y0), title=title); a.axis("off")
    k = (at[0] > [x0, y0]).all(1) & (at[0] < [x1, y1]).all(1); d = (at[1] - at[0])[k]
    print(f"the turn moves the returns of the crop by {np.linalg.norm(d, axis=1).mean():.1f} px, on average {d.mean(0).round(1)} (right, down)", file=sys.stderr)
    print(figures.save(fig, HERE / "docs/assets/ch09/chimney", "../assets/ch09/chimney", ALT), end="")


if __name__ == "__main__":
    main()
