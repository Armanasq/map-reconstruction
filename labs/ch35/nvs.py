"""The dataset's novel-view benchmark for Keble College 04, shared by Chapters 35 (NeRF) and 36 (Gaussian splatting).

Data: novel_view_synthesis_benchmark/training_data/nvs_keble_04.zip of the dataset (Tao et al. 2025), unpacked to
runs/nvs/nvs_keble_04: 1,007 images of the three cameras, undistorted by the dataset authors to pinhole images of
1000 x 534 px, with COLMAP poses in transforms_train_eval.json (nerfstudio convention: camera-to-world, x right, y up,
z backwards). 695 images named train_* come from the first 212 s of the walk, around the quad; 312 named eval_* come
from 213-355 s, on the lawn, and are the out-of-sequence test set.

Splits (Tao et al. 2025 evaluate one in every 10 images as in-sequence test views):
 train     the train_* images in name order, except every tenth (index % 10 == 5)
 in_seq    every tenth train_* image
 out_seq   all eval_* images
One model per method is trained on `train` and evaluated on both test sets. The paper trains a second model on all
695 train_* images for its out-of-sequence numbers; this lab does not, so its out-of-sequence model has seen 10 %
fewer images.

Metrics: PSNR on [0, 1] RGB; SSIM with an 11 x 11 Gaussian window (sigma 1.5) per channel, averaged (Wang et al.
2004, as in skimage's structural_similarity with gaussian_weights=True); LPIPS with AlexNet (Zhang et al. 2018,
package lpips 0.1.4).
Survey frame: the benchmark's COLMAP frame is mapped to the survey frame by the similarity that best aligns its
camera centres with the reference trajectory's camera centres at the image timestamps (Umeyama 1991 with scale). The
reference is used only for this alignment, the survey only for scoring.
"""
import json, re
from pathlib import Path
import numpy as np

ROOT = Path("runs/nvs/nvs_keble_04")
GL2CV = np.diag([1.0, -1.0, -1.0, 1.0])                    # OpenGL camera axes -> OpenCV (x right, y down, z forward)


def frames(root=ROOT):
    d = json.loads((Path(root) / "transforms_train_eval.json").read_text()); out = []
    for f in d["frames"]:
        name = f["file_path"].split("/")[-1]; kind, t = name.split("_")[0], float(re.search(r"_(\d+\.\d+)\.jpg", name).group(1))
        out.append(dict(path=str(Path(root) / f["file_path"]), kind=kind, t=t, cam=int(re.search(r"cam(\d)", f["file_path"]).group(1)),
                        K=np.array([[f["fl_x"], 0, f["cx"]], [0, f["fl_y"], f["cy"]], [0, 0, 1.0]]), w=int(f["w"]), h=int(f["h"]),
                        c2w=np.array(f["transform_matrix"]) @ GL2CV))
    out.sort(key=lambda x: x["path"])
    return out


def split(fr):
    tr = [f for f in fr if f["kind"] == "train"]
    return dict(train=[f for i, f in enumerate(tr) if i % 10 != 5], in_seq=[f for i, f in enumerate(tr) if i % 10 == 5],
                out_seq=[f for f in fr if f["kind"] == "eval"])


def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0); X, Y = src - ms, dst - md
    U, D, Vt = np.linalg.svd(Y.T @ X / len(src)); S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt; s = float(np.trace(np.diag(D) @ S) / X.var(0).sum())
    return s, R, md - s * R @ ms


def to_survey(fr):
    """Similarity (s, R, t) from the benchmark frame to the survey frame, and the RMS residual of the camera centres."""
    from recon3d import spires as SP
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    C, G = [], []
    for f in fr:
        W = SP.interp(ts, T, [f["t"]])[0] @ SP.T_BASE_LIDAR @ np.linalg.inv(SP.T_CAM_LIDAR[f["cam"]])
        if np.isfinite(W).all():
            C.append(f["c2w"][:3, 3]); G.append(W[:3, 3])
    C, G = np.array(C), np.array(G); s, R, t = umeyama(C, G); e = G - (s * C @ R.T + t)
    return (s, R, t), dict(cameras=len(C), rms_m=float(np.sqrt((e ** 2).sum(1).mean())), scale=s)


def psnr(a, b):
    return float(-10 * np.log10(np.mean((np.asarray(a, np.float64) - b) ** 2)))


def ssim(a, b, sigma=1.5, C1=0.01 ** 2, C2=0.03 ** 2):
    """Mean SSIM of two RGB images in [0, 1] (H, W, 3), Gaussian window, per channel then averaged."""
    from scipy.ndimage import gaussian_filter
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64); out = []
    f = lambda x: gaussian_filter(x, sigma, truncate=3.5)               # 11 x 11 window at sigma 1.5, as skimage
    for c in range(3):
        x, y = a[..., c], b[..., c]; mx, my = f(x), f(y)
        n = 121; cov = n / (n - 1)                                          # skimage's sample covariance
        vx, vy, vxy = cov * (f(x * x) - mx * mx), cov * (f(y * y) - my * my), cov * (f(x * y) - mx * my)
        S = ((2 * mx * my + C1) * (2 * vxy + C2)) / ((mx * mx + my * my + C1) * (vx + vy + C2))
        out.append(S[5:-5, 5:-5].mean())                                    # skimage crops (win_size - 1) / 2
    return float(np.mean(out))


def survey_scores(P, tree, thr=(0.05, 0.10), survey_pts=None, region_tree=None):
    """Precision of points P (survey frame) at the thresholds; recall of the survey points `survey_pts` if given."""
    d = tree.query(P, k=1, distance_upper_bound=1.0)[0]; out = dict(points=int(len(P)), median_m=float(np.median(d)))
    for th in thr:
        out[f"precision_{int(th * 100)}cm"] = float(np.mean(d < th))
    if survey_pts is not None:
        from scipy.spatial import cKDTree
        dr = cKDTree(P).query(survey_pts, k=1, distance_upper_bound=1.0)[0]
        for th in thr:
            r = float(np.mean(dr < th)); p = out[f"precision_{int(th * 100)}cm"]
            out[f"recall_{int(th * 100)}cm"] = r; out[f"f_{int(th * 100)}cm"] = 2 * p * r / (p + r) if p + r else 0.0
    return out


def lpips_model(dev="cuda"):
    """LPIPS (AlexNet). lpips 0.1.4 builds AlexNet with torchvision's deprecated `pretrained=True`, which torchvision maps
    to AlexNet_Weights.IMAGENET1K_V1 and warns about; those two deprecation messages, and only they, are silenced here."""
    import warnings, lpips
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The parameter 'pretrained' is deprecated")
        warnings.filterwarnings("ignore", message="Arguments other than a weight enum")
        return lpips.LPIPS(net="alex", verbose=False).to(dev)


def sparse_points(fr, root=ROOT):
    """The benchmark's COLMAP sparse points (exported by labs/ch35/prep_sparse.py) in the frame of the transforms file.
    The transforms file uses nerfstudio's axes, which permute and flip COLMAP's; the map is found, not assumed, as the
    similarity that carries the sparse model's camera centres onto the transforms file's centres of the same images
    (matched by camera and timestamp). Returns points, colours (0-1), training observations per point, and the fit."""
    c = np.load(Path(root) / "sparse_cams.npy"); key = {(round(t, 3), int(k)): np.array(x) for t, k, *x in c}
    A, B = [], []
    for f in fr:
        k = (round(f["t"], 3), f["cam"])
        if k in key:
            A.append(f["c2w"][:3, 3]); B.append(key[k])
    A, B = np.array(A), np.array(B); s, R, t = umeyama(B, A); e = A - (s * B @ R.T + t)
    X = s * np.load(Path(root) / "sparse_points.npy") @ R.T + t
    fit = dict(images=len(A), scale=float(s), rms=float(np.sqrt((e ** 2).sum(1).mean())), R=np.round(R, 6).tolist())
    return X, np.load(Path(root) / "sparse_colors.npy") / 255.0, np.load(Path(root) / "sparse_train_obs.npy"), fit
