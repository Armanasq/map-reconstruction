"""Chapter 34: multi-view stereo by plane sweeping on the GPU, with geometric-consistency fusion, on the dataset's
undistorted images of Keble College 04; scored against the survey next to a LiDAR map under the same protocol.

    python -W error -m labs.ch34.mvs OUT_DIR [--smoke] [--float32]          (the gs environment: torch 2.11 with CUDA)

Input: the 1,007 pinhole images (1000 x 534 or 539 px) of the dataset's novel-view benchmark for this sequence, with
its COLMAP poses (labs/ch35/nvs.py), carried to the survey frame by the similarity that aligns their centres with the
reference trajectory (metres; the survey is not used for this). The dataset paper scores OpenMVS on this sequence (Tao et al. 2025,
Table 4) but does not say from which images; they need not be these 1,007 (Section 34.6).

Method (Collins 1996; Gallup et al. 2007 for the sweep; Schoenberger et al. 2016 for the fusion rule):
 neighbours  for each reference image, the 4 nearest images whose centres are 0.3-3 m away and whose optical axes
             are within 30 deg of its own
 sweep       192 fronto-parallel planes, uniform in inverse depth between 1 and 100 m; each source image is warped
             onto each plane with grid_sample; the score of a pixel is the zero-mean normalised cross-correlation
             (ZNCC) over a 7 x 7 window, the mean of the best 2 of the 4 sources (occlusion)
 depth       the best plane, refined by a parabola through the scores of its neighbours (in inverse depth); kept
             if the score is at least 0.5
 fusion      a depth is consistent with a neighbour if, projected there and back through the neighbour's depth, it
             returns within 2 px and its depth differs by less than 1 % (COLMAP's fusion defaults); kept if
             consistent with at least 2 of the 4; kept pixels become points, merged in 1 cm voxels
 LiDAR map   for comparison: every 5th sweep between the first and last image, de-skewed with the reference
             trajectory (Chapter 14), returns at 1-60 m, merged in 1 cm voxels
Scoring: both clouds inside the survey's footprint (a 1 m cell holding survey points, within 1 m of its heights, as
Chapters 35 and 36); precision at 5 and 10 cm against the survey; recall of the survey points (every 20th) within
25 m of a camera.
All settings above were fixed before the first run and none is tuned on the survey.

Answerability, before the first run. The survey resolves 5 cm. The paper's OpenMVS on this sequence has precision
0.766 and recall 0.606 at 5 cm (Tao et al. 2025, Table 4); with millions of points, differences of 0.05 between two
methods on the same region are far above sampling noise.

Checks, written before the first run:
 V1 (known answer, synthetic) a textured plane tilted 30 deg, 4-8 m from a reference camera, seen by 4 source
    cameras 0.5 m around it, rendered exactly by ray casting: the sweep's median relative depth error below 1 % and
    its 90th percentile below 3 % over pixels that see the plane in all sources
 V2 (second implementation) the box-filter ZNCC equals a direct per-window computation (NumPy, float64) at 200
    random pixels within 1e-4 (first run: a drawn window was constant, where ZNCC is 0/0 and the direct formula
    warned; windows with a sum of squares below 1e-6 in either image are now drawn again, criterion unchanged)
 V3 (known answer) with the true depth maps of the V1 scene, at least 99 % of the plane pixels pass the fusion
    rule; with one depth map scaled by 1.05, fewer than 1 % of that map's pixels are consistent with it
 N3, N5, N6 the frame chain checks of Chapter 35
 A1 (accounting) points before voxel merging equal the sum over images of kept pixels
Predictions (not checks): precision and recall at 5 cm below the paper's OpenMVS (0.766, 0.606); the LiDAR map's
precision above the image map's; median relative depth error against the LiDAR below 3 % at consistent pixels.
History: the first full run was killed at the 20 GB memory limit while fusing (all 1,007 depth maps had been
computed), while merging with np.unique over rows of three coordinates (not tested as the cause). Merging now uses one int64 key
per voxel and a running set (VoxelSet), with the same rule (the first point of each voxel is kept); the smoke run
again gave the same results to the last digit. The second full run was killed at the same limit, again after all
depth maps; VoxelSet keeps the whole cloud in one sorted array (32 bytes a point) and copies it at every merge.
The cause was not isolated by a separate test. Fusion now uses ShardSet (same rule, 20 bytes a point, merges per
shard) and logs the stored point count and the process memory, so the next run measures what the cloud needs; the
smoke run was repeated and compared with the first (see below): all checks and the LiDAR scores
identical, the same 2,066,159 image points, their scores different in the sixth decimal (median 0.0410500 against
0.0410499 m) because points are stored in float32 (largest change 3.2e-6 m on a synthetic test).
The third full run fused all images (156,976,810 points from 202,340,749 kept pixels, 15.0 GB resident) and was
killed at the limit while scoring. By accounting, scoring held the float64 cloud (3.8 GB), its region copy (up to 3.8
GB) and a tree with its own float64 copy and indices (about 5 GB) on top of the 15 GB. Scoring now frees the depth
maps and images first, keeps the cloud in float32, computes the region and precision in chunks, and builds one tree
(scores_lean); the smoke run was repeated and compared.
Depth maps wait for the fusion in float16, which the text above did not say (found 22 Dec 2026): a stored depth is off by up to 4 mm
at 8 to 16 m, 8 mm at 16 to 32 m and 31 mm beyond 64 m. Measured on six reference images and their neighbours against the
survey: 1,244,995 points instead of 1,245,419, precision at 5 cm 0.5671 instead of 0.5674, median 44.80 mm instead of
44.78 mm. --float32 stores them unrounded (about 1 GB more memory); the published runs did not.
SMOKE (--smoke): 12 consecutive reference images (their neighbours drawn from all images), 50 LiDAR sweeps.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image
from labs.ch35 import nvs
from labs.ch35.nerf import survey_region, chain_checks

DEV = "cuda"; ND, ZMIN, ZMAX, WIN, KEEP, NSRC, TOPK = 192, 1.0, 100.0, 7, 0.5, 4, 2


# ---------------------------------------------------------------- the sweep
def box(x):
    return Fn.avg_pool2d(x, WIN, 1, WIN // 2, count_include_pad=False)


def zncc_maps(ref, warped):
    """ZNCC over WIN x WIN windows between ref (1, 1, H, W) and warped sources (S, 1, H, W)."""
    mr, mw = box(ref), box(warped)
    vr = (box(ref * ref) - mr * mr).clamp(min=1e-8); vw = (box(warped * warped) - mw * mw).clamp(min=1e-8)
    return (box(ref * warped) - mr * mw) / torch.sqrt(vr * vw)


def sweep(ref, Kr, srcs, Ks, Rs, ts, hw_src):
    """ref (H, W) gray in [0, 1]; srcs (S, Hp, Wp) padded; Ks (S, 3, 3); Rs, ts: source_from_reference; hw_src (S, 2).
    Returns z-depth (H, W) and score (H, W)."""
    H, W = ref.shape; S = srcs.shape[0]
    v, u = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32), torch.arange(W, device=DEV, dtype=torch.float32), indexing="ij")
    ray = torch.stack([(u + 0.5 - Kr[0, 2]) / Kr[0, 0], (v + 0.5 - Kr[1, 2]) / Kr[1, 1], torch.ones_like(u)], -1)       # z = 1
    inv = torch.linspace(1 / ZMIN, 1 / ZMAX, ND, device=DEV); scores = torch.empty(ND, H, W, device=DEV)
    r = ref[None, None]; Hp, Wp = srcs.shape[1:]
    for k in range(ND):
        X = ray / inv[k]                                                                       # (H, W, 3)
        Y = torch.einsum("sij,hwj->shwi", Rs, X) + ts[:, None, None]                            # (S, H, W, 3)
        z = Y[..., 2].clamp(min=1e-6); x = Ks[:, None, None, 0, 0] * Y[..., 0] / z + Ks[:, None, None, 0, 2]
        y = Ks[:, None, None, 1, 1] * Y[..., 1] / z + Ks[:, None, None, 1, 2]
        ok = (Y[..., 2] > 0.05) & (x > 0) & (y > 0) & (x < hw_src[:, 1, None, None]) & (y < hw_src[:, 0, None, None])
        g = torch.stack([2 * x / Wp - 1, 2 * y / Hp - 1], -1)
        w = Fn.grid_sample(srcs[:, None], g, mode="bilinear", padding_mode="zeros", align_corners=False)
        c = zncc_maps(r, w)[:, 0]; c = torch.where(ok, c, torch.full_like(c, -1.0))
        scores[k] = torch.topk(c, TOPK, dim=0).values.mean(0)
    best = scores.argmax(0); s0 = scores.gather(0, best[None])[0]
    lo = scores.gather(0, (best - 1).clamp(min=0)[None])[0]; hi = scores.gather(0, (best + 1).clamp(max=ND - 1)[None])[0]
    den = lo - 2 * s0 + hi; off = torch.where((best > 0) & (best < ND - 1) & (den < 0), 0.5 * (lo - hi) / den, torch.zeros_like(den)).clamp(-0.5, 0.5)
    step = inv[1] - inv[0]; z = 1 / (inv[0] + (best.float() + off) * step)
    return z, s0


# ---------------------------------------------------------------- fusion
def consistent(z_r, K_r, z_n, K_n, R_nr, t_nr, hw_n):
    """Per pixel of the reference depth map z_r: is it consistent with neighbour depth map z_n (padded)?"""
    H, W = z_r.shape
    v, u = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32), torch.arange(W, device=DEV, dtype=torch.float32), indexing="ij")
    X = torch.stack([(u + 0.5 - K_r[0, 2]) / K_r[0, 0], (v + 0.5 - K_r[1, 2]) / K_r[1, 1], torch.ones_like(u)], -1) * z_r[..., None]
    Y = X @ R_nr.T + t_nr; zy = Y[..., 2].clamp(min=1e-6)
    x = K_n[0, 0] * Y[..., 0] / zy + K_n[0, 2]; y = K_n[1, 1] * Y[..., 1] / zy + K_n[1, 2]
    ok = (Y[..., 2] > 0.05) & (x >= 0) & (y >= 0) & (x < hw_n[1]) & (y < hw_n[0])
    xi, yi = x.long().clamp(0, z_n.shape[1] - 1), y.long().clamp(0, z_n.shape[0] - 1); zn = z_n[yi, xi]
    Xn = torch.stack([(xi.float() + 0.5 - K_n[0, 2]) / K_n[0, 0], (yi.float() + 0.5 - K_n[1, 2]) / K_n[1, 1], torch.ones_like(zn)], -1) * zn[..., None]
    Xb = (Xn - t_nr) @ R_nr                                                                    # back in the reference frame
    zb = Xb[..., 2].clamp(min=1e-6); xb = K_r[0, 0] * Xb[..., 0] / zb + K_r[0, 2]; yb = K_r[1, 1] * Xb[..., 1] / zb + K_r[1, 2]
    reproj = torch.sqrt((xb - (u + 0.5)) ** 2 + (yb - (v + 0.5)) ** 2)
    return ok & (zn > 0) & (reproj < 2.0) & ((zn - Y[..., 2]).abs() < 0.01 * Y[..., 2])


# ---------------------------------------------------------------- checks
def textured_plane_scene(seed=34):
    """A plane through (0, 0, 6) with normal tilted 30 deg about y; texture = smoothed noise in plane coordinates."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    tex = Fn.avg_pool2d(torch.rand(1, 1, 1024, 1024, generator=g), 3, 1, 1)[0, 0].to(DEV)
    n = torch.tensor([np.sin(np.radians(30)), 0, -np.cos(np.radians(30))], device=DEV, dtype=torch.float32); p0 = torch.tensor([0, 0, 6.0], device=DEV)
    e1 = torch.tensor([np.cos(np.radians(30)), 0, np.sin(np.radians(30))], device=DEV, dtype=torch.float32); e2 = torch.tensor([0, 1.0, 0], device=DEV)
    K = torch.tensor([[400.0, 0, 160], [0, 400.0, 120], [0, 0, 1]], device=DEV); H, W = 240, 320

    def render(Rcw, tcw):                                      # camera_from_world; returns image and z-depth
        v, u = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32), torch.arange(W, device=DEV, dtype=torch.float32), indexing="ij")
        d = torch.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1)
        dw = d @ Rcw; c = -Rcw.T @ tcw                          # ray directions (z-depth scaled) and centre in world
        s = ((p0 - c) @ n) / (dw @ n); Xw = c + s[..., None] * dw
        a, b = (Xw - p0) @ e1, (Xw - p0) @ e2                  # plane coordinates, m
        gx = torch.stack([a / 4.0, b / 4.0], -1)[None]         # texture spans 8 x 8 m
        img = Fn.grid_sample(tex[None, None], gx, align_corners=False)[0, 0]
        return img, s                                          # s is the z-depth because d has unit z
    return render, K, (H, W)


def rig(offsets):
    out = []
    for o in offsets:
        R = torch.eye(3, device=DEV); t = -torch.tensor(o, device=DEV, dtype=torch.float32); out.append((R, t))
    return out


def v_checks():
    render, K, (H, W) = textured_plane_scene()
    cams = rig([(0, 0, 0), (0.5, 0, 0), (-0.5, 0, 0), (0, 0.5, 0), (0, -0.5, 0)])
    imgs, deps = zip(*[render(R, t) for R, t in cams])
    Rs = torch.stack([c[0] for c in cams[1:]]); ts = torch.stack([c[1] - c[0] @ cams[0][1] for c in cams[1:]])        # source_from_reference
    hw = torch.tensor([[H, W]] * 4, device=DEV, dtype=torch.float32)
    z, s = sweep(imgs[0], K, torch.stack(imgs[1:]), K[None].repeat(4, 1, 1), Rs, ts, hw)
    # pixels that see the plane in all sources and lie away from the image border
    vis = torch.ones(H, W, dtype=torch.bool, device=DEV); vis[:6] = vis[-6:] = vis[:, :6] = vis[:, -6:] = False
    for k in range(4):
        vis &= consistent(deps[0], K, deps[k + 1], K, Rs[k], ts[k], hw[k]) | False
    rel = ((z - deps[0]).abs() / deps[0])[vis]
    V1 = dict(pixels=int(vis.sum()), median_rel=float(rel.median()), p90_rel=float(rel.quantile(0.9)))
    V1["PASS"] = bool(V1["median_rel"] < 0.01 and V1["p90_rel"] < 0.03)
    # V2: ZNCC against a direct computation at random pixels
    ref, src = imgs[0][None, None].double(), imgs[1][None, None].double()
    Z = zncc_maps(imgs[0][None, None], imgs[1][None, None])[0, 0].cpu().numpy(); A, B = ref[0, 0].cpu().numpy(), src[0, 0].cpu().numpy()
    g = np.random.default_rng(34); err = []
    while len(err) < 200:                                     # ZNCC is undefined on a constant window: draw again
        y, x = g.integers(3, H - 3), g.integers(3, W - 3); a = A[y - 3:y + 4, x - 3:x + 4].ravel(); b = B[y - 3:y + 4, x - 3:x + 4].ravel()
        a, b = a - a.mean(), b - b.mean()
        if (a @ a) > 1e-6 and (b @ b) > 1e-6:
            err.append(abs(Z[y, x] - (a @ b) / np.sqrt((a @ a) * (b @ b))))
    V2 = dict(max_abs_diff=float(max(err)), PASS=bool(max(err) < 1e-4))
    # V3: fusion rule on true depth maps, and on a map scaled by 1.05
    full = torch.zeros(H, W, dtype=torch.int32, device=DEV); scaled = torch.zeros_like(full)
    for k in range(4):
        full += consistent(deps[0], K, deps[k + 1], K, Rs[k], ts[k], hw[k]).int()
        scaled += consistent(deps[0] * 1.05, K, deps[k + 1], K, Rs[k], ts[k], hw[k]).int()
    inner = torch.zeros(H, W, dtype=torch.bool, device=DEV); inner[20:-20, 30:-30] = True
    V3 = dict(true_pass=float((full[inner] >= 2).float().mean()), scaled_pass=float((scaled[inner] >= 1).float().mean()))
    V3["PASS"] = bool(V3["true_pass"] >= 0.99 and V3["scaled_pass"] < 0.01)
    return V1, V2, V3


# ---------------------------------------------------------------- real data
def load(fr, sim):
    s, Rm, t = sim; ims, poses, Ks, hw = [], [], [], []
    for f in fr:
        im = np.asarray(Image.open(f["path"]).convert("L"), np.float32) / 255; ims.append(torch.from_numpy(im)); hw.append(im.shape)
        c2w = f["c2w"]; Rw = Rm @ c2w[:3, :3]; Cw = s * Rm @ c2w[:3, 3] + t                # metric, survey frame
        T = np.eye(4); T[:3, :3] = Rw.T; T[:3, 3] = -Rw.T @ Cw; poses.append(T); Ks.append(f["K"])                   # camera_from_world
    Hm, Wm = max(h for h, _ in hw), max(w for _, w in hw)
    stack = torch.stack([Fn.pad(i, (0, Wm - i.shape[1], 0, Hm - i.shape[0])) for i in ims]).to(DEV)
    return stack, np.array(poses), np.array(Ks), np.array(hw)


def neighbours(poses):
    C = np.array([-P[:3, :3].T @ P[:3, 3] for P in poses]); A = np.array([P[2, :3] for P in poses]); out = []
    for i in range(len(poses)):
        d = np.linalg.norm(C - C[i], axis=1); ang = np.degrees(np.arccos(np.clip(A @ A[i], -1, 1)))
        c = np.nonzero((d >= 0.3) & (d <= 3.0) & (ang < 30))[0]; out.append(c[np.argsort(d[c])][:NSRC])
    return out


def rel_pose(Pa, Pb):
    """b_from_a for camera_from_world poses."""
    T = Pb @ np.linalg.inv(Pa); return torch.tensor(T[:3, :3], dtype=torch.float32, device=DEV), torch.tensor(T[:3, 3], dtype=torch.float32, device=DEV)


def lidar_check(fr, idx, poses, Ks, deps, keep):
    from recon3d import spires as SP
    sw = SP.Sweeps("kb04"); ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); rel = []
    for i in idx:
        j = int(np.argmin(np.abs(sw.t - fr[i]["t"]))); P = SP.deskew(sw[j], ts, T)["p"]
        Y = P @ poses[i][:3, :3].T + poses[i][:3, 3]; Y = Y[Y[:, 2] > 0.5]
        u = Ks[i][0, 0] * Y[:, 0] / Y[:, 2] + Ks[i][0, 2]; v = Ks[i][1, 1] * Y[:, 1] / Y[:, 2] + Ks[i][1, 2]
        H, W = deps[i].shape; ok = (u >= 0) & (v >= 0) & (u < W) & (v < H); ui, vi, z = u[ok].astype(int), v[ok].astype(int), Y[ok, 2]
        m = keep[i][vi, ui]; rel.append(np.abs(deps[i][vi[m], ui[m]] - z[m]) / z[m])
    rel = np.concatenate(rel); return dict(pixels=int(len(rel)), median_rel=float(np.median(rel)), p90_rel=float(np.quantile(rel, 0.9)))


def voxel_keys(P, size=0.01):
    """One int64 per 1 cm voxel: 21 bits per axis, offset by 2^20 voxels (valid within 10 km of the origin)."""
    k = np.floor(P / size).astype(np.int64) + (1 << 20)
    if (k < 0).any() or (k >= (1 << 21)).any():
        raise ValueError("point outside the voxel key range")
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def voxel_merge(P, size=0.01):
    """Keep the first point of each voxel, in input order."""
    _, i = np.unique(voxel_keys(P, size), return_index=True); return P[np.sort(i)]


class VoxelSet:
    """Points merged in 1 cm voxels, added batch by batch; keeps the first point seen in each voxel."""
    def __init__(self):
        self.keys = np.empty(0, np.int64); self.pts = np.empty((0, 3), np.float64)

    def add(self, P):
        k = voxel_keys(P); k, i = np.unique(k, return_index=True); P = P[i]
        new = ~np.isin(k, self.keys, assume_unique=True)
        keys = np.concatenate([self.keys, k[new]]); pts = np.concatenate([self.pts, P[new]])
        o = np.argsort(keys, kind="stable"); self.keys, self.pts = keys[o], pts[o]


class ShardSet:
    """The same rule as VoxelSet (first point seen in each 1 cm voxel) with bounded memory: points go to one of 64
    shards by voxel key, are stored as float32 with their int64 key (20 bytes a point), and each shard is reduced on
    its own when it grows, so no step sorts or copies the whole cloud."""
    NS, COMPACT = 64, 4_000_000

    def __init__(self):
        self.k = [[] for _ in range(self.NS)]; self.p = [[] for _ in range(self.NS)]; self.n = [0] * self.NS

    def _compact(self, s):
        k = np.concatenate(self.k[s]); p = np.concatenate(self.p[s]); _, i = np.unique(k, return_index=True); i.sort()
        self.k[s], self.p[s], self.n[s] = [k[i]], [p[i]], len(i)

    def add(self, P):
        k = voxel_keys(P); sh = ((k ^ (k >> 21) ^ (k >> 42)) % self.NS).astype(np.int64); P = P.astype(np.float32)
        o = np.argsort(sh, kind="stable"); b = np.searchsorted(sh[o], np.arange(self.NS + 1))
        for s in range(self.NS):
            m = o[b[s]:b[s + 1]]
            if len(m):
                self.k[s].append(k[m]); self.p[s].append(P[m]); self.n[s] += len(m)
                if self.n[s] > self.COMPACT:
                    self._compact(s)

    def points(self):
        for s in range(self.NS):
            if self.k[s]:
                self._compact(s)
        return np.concatenate([self.p[s][0] for s in range(self.NS) if self.k[s]]).astype(np.float64)


def scores_lean(P32, tree, sub, thr=(0.05, 0.10)):
    """nvs.survey_scores for a large float32 cloud: precision queried in chunks; recall from a tree built on the
    cloud itself (cKDTree stores a float64 copy, so the float32 array is the only other copy held)."""
    from scipy.spatial import cKDTree
    d = np.concatenate([tree.query(P32[a:a + 5_000_000].astype(np.float64), k=1, distance_upper_bound=1.0)[0]
                        for a in range(0, len(P32), 5_000_000)])
    out = dict(points=int(len(P32)), median_m=float(np.median(d)))
    for th in thr:
        out[f"precision_{int(th * 100)}cm"] = float(np.mean(d < th))
    del d
    dr = cKDTree(P32, balanced_tree=False, compact_nodes=False).query(sub, k=1, distance_upper_bound=1.0)[0]
    for th in thr:
        r = float(np.mean(dr < th)); p = out[f"precision_{int(th * 100)}cm"]
        out[f"recall_{int(th * 100)}cm"] = r; out[f"f_{int(th * 100)}cm"] = 2 * p * r / (p + r) if p + r else 0.0
    return out


def rss_gb():
    with open("/proc/self/status") as f:
        return next(int(l.split()[1]) for l in f if l.startswith("VmRSS")) / 2 ** 20


def lidar_map(fr, every, n_max=None):
    from recon3d import spires as SP
    sw = SP.Sweeps("kb04"); ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    t0, t1 = min(f["t"] for f in fr), max(f["t"] for f in fr); idx = np.nonzero((sw.t >= t0) & (sw.t <= t1))[0][::every]
    if n_max:
        idx = idx[:n_max]
    vs, acc = VoxelSet(), []
    for j in idx:
        d = SP.deskew(sw[j], ts, T); acc.append(d["p"][np.isfinite(d["p"]).all(1)])
        if len(acc) == 50:
            vs.add(np.concatenate(acc)); acc = []
    if acc:
        vs.add(np.concatenate(acc))
    return vs.pts, len(idx)


def main(out, smoke, float32=False):
    from recon3d.runrec import RunRecord
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True)
    with RunRecord(out, dict(smoke=smoke, planes=ND, zmin=ZMIN, zmax=ZMAX, win=WIN, keep=KEEP, sources=NSRC, topk=TOPK), []) as rec:
        log = lambda *a: print(*a, flush=True); res = {}
        V1, V2, V3 = v_checks(); log("V1", V1); log("V2", V2); log("V3", V3); res.update(V1=V1, V2=V2, V3=V3)
        fr = nvs.frames(); sim, N3 = nvs.to_survey(fr); N3["PASS"] = bool(N3["rms_m"] < 0.05); log("N3", N3)
        tree, region, sub = survey_region(fr, sim); N5, N6 = chain_checks(fr, sim, tree, region); log("N5", N5); log("N6", N6); res.update(N3=N3, N5=N5, N6=N6)
        stack, poses, Ks, hw = load(fr, sim); nb = neighbours(poses); Kt = torch.tensor(Ks, dtype=torch.float32, device=DEV)
        hwt = torch.tensor(hw, dtype=torch.float32, device=DEV)
        refs = list(range(300, 312)) if smoke else list(range(len(fr)))
        need = sorted(set(refs) | {int(j) for i in refs for j in nb[i]})                  # depth maps needed for fusion
        log("references", len(refs), "depth maps", len(need), "with fewer than 2 neighbours", int(sum(len(nb[i]) < 2 for i in refs)))
        deps, scores = {}, {}; t0 = time.time()
        for n, i in enumerate(need):
            if len(nb[i]) < TOPK:                                # too few neighbours for the best-2 score: no depth map
                continue
            Rs, ts = zip(*[rel_pose(poses[i], poses[j]) for j in nb[i]]); h, w = hw[i]
            z, s = sweep(stack[i, :h, :w], Kt[i], stack[list(nb[i])], Kt[list(nb[i])], torch.stack(Rs), torch.stack(ts), hwt[list(nb[i])])
            z = torch.where(s >= KEEP, z, torch.zeros_like(z)); deps[i] = (z if float32 else z.half()).cpu(); scores[i] = float((s >= KEEP).float().mean())
            if n % 50 == 0:
                log(f"depth map {n}/{len(need)} kept {scores[i]:.2f} {time.time() - t0:.0f}s")
        vs, pts, kept_total, keep_masks, appended = ShardSet(), [], 0, {}, 0
        for i in refs:
            if i not in deps:
                continue
            zr = deps[i].float().to(DEV); cnt = torch.zeros_like(zr, dtype=torch.int32)
            for j in nb[i]:
                if int(j) in deps:
                    R_, t_ = rel_pose(poses[i], poses[j]); zn = deps[int(j)].float().to(DEV)
                    cnt += consistent(zr, Kt[i], zn, Kt[j], R_, t_, hwt[j]).int()
            keep = (cnt >= 2) & (zr > 0); kept_total += int(keep.sum()); keep_masks[i] = keep.cpu().numpy()
            v, u = torch.nonzero(keep, as_tuple=True); z = zr[v, u]
            X = torch.stack([(u.float() + 0.5 - Kt[i][0, 2]) / Kt[i][0, 0], (v.float() + 0.5 - Kt[i][1, 2]) / Kt[i][1, 1], torch.ones_like(z)], -1) * z[:, None]
            Pw = (X.double().cpu().numpy() - poses[i][:3, 3]) @ poses[i][:3, :3]; pts.append(Pw); appended += len(Pw)
            if len(pts) >= 20:
                vs.add(np.concatenate(pts)); pts = []
                if len(keep_masks) % 100 < 20:
                    log(f"fusion {len(keep_masks)}/{len(refs)} points appended {appended} stored {sum(vs.n)} rss {rss_gb():.1f} GB")
        if pts:
            vs.add(np.concatenate(pts))
        P = vs.points(); del vs; res["A1"] = dict(kept_pixels=kept_total, points_before_merging=appended, PASS=bool(appended == kept_total))
        log("fused points", len(P), "kept pixels", kept_total, f"rss {rss_gb():.1f} GB", f"{time.time() - t0:.0f}s"); res["fusion_rss_gb"] = rss_gb()
        ci = refs[::max(1, len(refs) // 12)][:12]
        res["lidar_depth"] = lidar_check(fr, ci, poses, Ks, {i: deps[i].float().numpy() for i in ci}, keep_masks); log("lidar_depth", res["lidar_depth"])
        del deps, keep_masks, stack; torch.cuda.empty_cache()
        n_merged = len(P); k = np.concatenate([region(P[a:a + 10_000_000]) for a in range(0, len(P), 10_000_000)])
        Pm = P[k].astype(np.float32); del P; log(f"in region {len(Pm)} of {n_merged}, rss {rss_gb():.1f} GB")
        np.save(out / "mvs_points.npy", Pm[::max(1, len(Pm) // 3_000_000)])
        res["mvs"] = scores_lean(Pm, tree, sub) | dict(points_merged=int(n_merged), in_region=int(len(Pm))); del Pm; log("mvs", res["mvs"], f"rss {rss_gb():.1f} GB")
        L, nsw = lidar_map(fr, 5, 50 if smoke else None); kl = region(L)
        res["lidar_map"] = nvs.survey_scores(L[kl], tree, survey_pts=sub) | dict(sweeps=int(nsw), points_merged=int(len(L)), in_region=int(kl.sum())); log("lidar_map", res["lidar_map"])
        res["PASS"] = bool(all(res[c]["PASS"] for c in ("V1", "V2", "V3", "N3", "N5", "N6", "A1")))
        (out / "mvs.json").write_text(json.dumps(res, indent=1)); log("PASS", res["PASS"])


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv, "--float32" in sys.argv)
