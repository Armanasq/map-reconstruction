"""Export the benchmark's COLMAP sparse model (runs/nvs/nvs_keble_04/sparse) for check N5 of nerf.py and the initial
Gaussians of labs/ch36/splat.py: its 3D points and their colours, and, per image, timestamp, camera and centre. Runs in the recon3d environment, which has pycolmap.
    python -W error -m labs.ch35.prep_sparse
"""
import re
import numpy as np
import pycolmap
from labs.ch35 import nvs

r = pycolmap.Reconstruction("runs/nvs/nvs_keble_04/sparse"); rows = []
for im in r.images.values():
    cf = im.cam_from_world; cf = cf() if callable(cf) else cf; M = cf.matrix()
    rows.append([float(re.search(r"(\d+\.\d+)\.jpg", im.name).group(1)), int(re.search(r"cam(\d)", im.name).group(1)), *(-M[:3, :3].T @ M[:3, 3])])
np.save("runs/nvs/nvs_keble_04/sparse_points.npy", np.array([p.xyz for p in r.points3D.values()]))
np.save("runs/nvs/nvs_keble_04/sparse_colors.npy", np.array([p.color for p in r.points3D.values()], np.uint8))
np.save("runs/nvs/nvs_keble_04/sparse_cams.npy", np.array(rows))
# the sparse model holds 8,430 images of the whole site, the test images among them: count, per point, the training
# images (the `train` split of nvs.py, matched by camera and by timestamp to 1 ms) that observe it
sp = nvs.split(nvs.frames()); is_tr = {}
tr = {c: np.sort([f["t"] for f in sp["train"] if f["cam"] == c]) for c in range(3)}
for i, im in r.images.items():
    t = float(re.search(r"(\d+\.\d+)\.jpg", im.name).group(1)); c = int(re.search(r"cam(\d)", im.name).group(1))
    j = np.clip(np.searchsorted(tr[c], t), 1, len(tr[c]) - 1); is_tr[i] = bool(min(abs(tr[c][j] - t), abs(tr[c][j - 1] - t)) < 1e-3)
n = np.array([len({e.image_id for e in p.track.elements if is_tr[e.image_id]}) for p in r.points3D.values()])
np.save("runs/nvs/nvs_keble_04/sparse_train_obs.npy", n.astype(np.int32))
print(len(r.points3D), "points,", len(rows), "images,", sum(is_tr.values()), "of them training images;", int((n >= 2).sum()), "points seen by >= 2 training images")
