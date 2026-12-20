"""Chapter 36: 3D Gaussian splatting with gsplat 1.5.3 (Kerbl et al. 2023; Ye et al. 2025), trained on the dataset's
novel-view benchmark for Keble College 04 with the same splits and metrics as Chapter 35 (labs/ch35/nvs.py).

    python -W error -m labs.ch36.splat OUT_DIR [--smoke]          (the gs environment: torch 2.11 with CUDA)

Model and training, following gsplat's simple_trainer defaults unless stated:
 - initial Gaussians: the benchmark's COLMAP sparse points (labs/ch35/prep_sparse.py) that at least two training
   images observe (the sparse model covers the whole site and holds the test images too; points only they see are
   left out so that no test image shapes the model), colour from the points, scale
   the mean distance to the 3 nearest neighbours, opacity 0.1, identity rotation
 - colour: spherical harmonics up to degree 3, one more degree every 1,000 steps
 - loss 0.8 L1 + 0.2 (1 - SSIM), one training image per step, 5,000 steps as in the benchmark paper
 - Adam learning rates: means 1.6e-4 x scene scale (decaying to 1 % over the run), scales 5e-3, rotations 1e-3,
   opacities 5e-2, SH degree 0 2.5e-3, higher degrees 2.5e-3 / 20
 - densification: gsplat's DefaultStrategy (clone, split and prune from step 500 every 100, opacity reset every 3,000)
Geometry: expected depth (render mode RGB+ED) at every 8th pixel of each training image, kept where the opacity is
above 0.5, then moved to the survey frame and scored exactly as in Chapter 35.

Answerability: as Chapter 35. The paper's splatfacto (nerfstudio's 3DGS) on these images gives 20.47 dB in sequence
and 19.92 dB out of sequence (Tao et al. 2025, Table 5).

Checks, written before the first run:
 G1 (known answer, closed form) gsplat renders one isotropic Gaussian of standard deviation s = 0.1 m and opacity 0.8
    at depth z = 5 m on the optical axis of a 500 px focal-length camera, colour (1, 1, 1), black background. Its
    projection has variance (f s / z)^2 + 0.3 px^2 (gsplat's eps2d), so pixel values follow
    0.8 exp(-r^2 / (2 ((f s / z)^2 + 0.3))) with r the distance of the pixel centre from the principal point;
    largest difference over a 201 x 201 image below 1e-3
 G2 (known answer) the expected depth of that render at the centre pixel equals z within 1e-4 m
 N2, N3, N4, N5, N6 as in Chapter 35
 G3 (added after the second smoke run, before the third; see History) the sparse model's camera centres, carried by
    the similarity nvs.sparse_points finds, meet the transforms file's centres of the same images with an RMS below
    1e-6 (the two come from one COLMAP model, so the map is exact)
History: the first smoke run failed G1 (largest difference 0.00388) and G2 (6.25 m). labs/ch36/diag_g.py found both
causes by test. G1: gsplat leaves out a Gaussian wherever its alpha is below 1/255, as the 3DGS rasteriser does;
where the model's alpha is at least 1/255 the render agrees to 7.3e-8. G1 stays failed as written, and G1b, written
after that test and labelled so, checks the model with the cut-off (difference below 1e-4 above it, exactly 0 below).
G2: g_checks divided the "ED" render by alpha, which gsplat has already done; the division was removed, the
criterion is unchanged, and the smoke was run again. The overall PASS uses G1b in place of G1.
The second smoke run passed its checks but rendered a grey blur (10.98 dB in sequence after 300 steps, where the
Chapter 35 field had 18.62 dB). Test: the sparse model's camera centres against the transforms file's centres of the
same 1,007 images. They agree to 1.7e-15 only after the map x' = y, y' = x, z' = -z (nerfstudio's axes against
COLMAP's), so the initial Gaussians had been placed in the wrong frame. nvs.sparse_points now finds that map from the
cameras, G3 checks it, and the smoke was run a third time.
Predictions (not checks): in-sequence PSNR within 2 dB of 20.47; out-of-sequence below in-sequence; rendering at least
10 times faster per image than the Chapter 35 field; geometric precision at 5 cm below the paper's OpenMVS (0.766).
SMOKE (--smoke): 300 steps, 3 test images per set, geometry from 20 training images.
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image
from gsplat import rasterization, DefaultStrategy
from labs.ch35 import nvs
from labs.ch35.nerf import Rays, survey_region, chain_checks

DEV = "cuda"


def g_checks():
    f, s, z, op, n = 500.0, 0.1, 5.0, 0.8, 201
    mean = torch.tensor([[0, 0, z]], device=DEV); q = torch.tensor([[1.0, 0, 0, 0]], device=DEV)
    sc = torch.full((1, 3), s, device=DEV); K = torch.tensor([[[f, 0, n / 2], [0, f, n / 2], [0, 0, 1]]], device=DEV)
    img, alpha, _ = rasterization(mean, q, sc, torch.tensor([op], device=DEV), torch.ones(1, 3, device=DEV), torch.eye(4, device=DEV)[None], K, n, n,
                                  render_mode="RGB+ED", packed=False)
    I = img[0, ..., 0].cpu().double().numpy(); D = img[0, ..., 3].cpu().double().numpy()      # ED is already divided by alpha
    v, u = np.mgrid[0:n, 0:n] + 0.5; r2 = (u - n / 2) ** 2 + (v - n / 2) ** 2; var = (f * s / z) ** 2 + 0.3
    T = op * np.exp(-r2 / (2 * var)); e = float(np.abs(I - T).max())
    G1 = dict(max_abs_diff=e, peak=float(I.max()), peak_true=float(T.max()), PASS=bool(e < 1e-3))
    hi, lo = T >= 1 / 255 + 1e-4, T < 1 / 255 - 1e-4                                   # G1b: the 1/255 cut-off
    G1["b"] = dict(max_diff_above=float(np.abs(I - T)[hi].max()), max_render_below=float(I[lo].max()))
    G1["b"]["PASS"] = bool(G1["b"]["max_diff_above"] < 1e-4 and G1["b"]["max_render_below"] == 0.0)
    G2 = dict(depth=float(D[n // 2, n // 2]), PASS=bool(abs(D[n // 2, n // 2] - z) < 1e-4))
    return G1, G2


def ssim_t(a, b, C1=0.01 ** 2, C2=0.03 ** 2):
    """Differentiable SSIM (11 x 11 Gaussian window, sigma 1.5) of images (1, 3, H, W)."""
    g = torch.exp(-((torch.arange(11, device=a.device) - 5.0) ** 2) / (2 * 1.5 ** 2)); g = g / g.sum(); w = (g[:, None] @ g[None])[None, None].repeat(3, 1, 1, 1)
    f = lambda x: Fn.conv2d(x, w, groups=3)
    ma, mb = f(a), f(b); va, vb, vab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    return (((2 * ma * mb + C1) * (2 * vab + C2)) / ((ma ** 2 + mb ** 2 + C1) * (va + vb + C2))).mean()


def init_params(norm, fr):
    from scipy.spatial import cKDTree
    X, col, nobs, fit = nvs.sparse_points(fr); keep = nobs >= 2; X, col = X[keep], col[keep]
    Xn = (X - norm[0]) / norm[1]; d = cKDTree(Xn).query(Xn, k=4)[0][:, 1:].mean(1); d = np.clip(d, 1e-7, None)
    N = len(Xn); sh = torch.zeros(N, 16, 3); sh[:, 0] = (torch.tensor(col, dtype=torch.float32) - 0.5) / 0.28209479177387814
    p = torch.nn.ParameterDict(dict(means=torch.tensor(Xn, dtype=torch.float32), scales=torch.log(torch.tensor(d, dtype=torch.float32))[:, None].repeat(1, 3),
                                    quats=torch.tensor([[1.0, 0, 0, 0]]).repeat(N, 1), opacities=torch.logit(torch.full((N,), 0.1)),
                                    sh0=sh[:, :1].clone(), shN=sh[:, 1:].clone())).to(DEV)
    return p, fit


def render(p, viewmat, K, w, h, sh_deg, mode="RGB"):
    return rasterization(p["means"], p["quats"], torch.exp(p["scales"]), torch.sigmoid(p["opacities"]), torch.cat([p["sh0"], p["shN"]], 1),
                         viewmat[None], K[None], w, h, sh_degree=sh_deg, render_mode=mode, packed=False)


def view(R, k):
    c2w = R.Ct[k]; return torch.linalg.inv(c2w), R.Kt[k], int(R.hw[k, 1]), int(R.hw[k, 0])


def train(R, steps, log, scene_scale, fr):
    p, fit = init_params(R.norm, fr); G3 = dict(fit, PASS=bool(fit["rms"] < 1e-6)); log("G3", G3); torch.manual_seed(36); g = torch.Generator().manual_seed(36)
    lr = dict(means=1.6e-4 * scene_scale, scales=5e-3, quats=1e-3, opacities=5e-2, sh0=2.5e-3, shN=2.5e-3 / 20)
    opt = {k: torch.optim.Adam([v], lr=lr[k], eps=1e-15) for k, v in p.items()}
    sch = torch.optim.lr_scheduler.ExponentialLR(opt["means"], gamma=0.01 ** (1.0 / steps))
    st = DefaultStrategy(); st.check_sanity(p, opt); state = st.initialize_state(scene_scale=scene_scale); t0 = time.time(); hist = []
    for s in range(steps):
        k = int(torch.randint(0, len(R.fr), (1,), generator=g)); vm, K, w, h = view(R, k)
        img, _, info = render(p, vm, K, w, h, min(3, s // 1000))
        gt = R.img[k, :h, :w].float()[None] / 255
        st.step_pre_backward(p, opt, state, s, info)
        a, b = img.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)
        loss = 0.8 * (img - gt).abs().mean() + 0.2 * (1 - ssim_t(a, b))
        loss.backward()
        for o in opt.values():
            o.step(); o.zero_grad(set_to_none=True)
        sch.step(); st.step_post_backward(p, opt, state, s, info, packed=False)
        if s % 100 == 0 or s == steps - 1:
            lv = loss.item(); hist.append((s, lv, len(p["means"]), time.time() - t0)); log(f"step {s} loss {lv:.4f} gaussians {len(p['means'])} {time.time() - t0:.0f}s")
    return p, hist, G3


@torch.no_grad()
def evaluate(p, fr, norm, lp, n=None):
    R = Rays(fr if n is None else fr[:n], norm); rows = []
    for k in range(len(R.fr)):
        vm, K, w, h = view(R, k); torch.cuda.synchronize(); t = time.time(); img, _, _ = render(p, vm, K, w, h, 3); torch.cuda.synchronize(); dt = time.time() - t
        pred = img[0].clamp(0, 1).cpu().numpy(); gt = R.img[k, :h, :w].float().cpu().numpy() / 255
        lv = float(lp(torch.from_numpy(pred).permute(2, 0, 1)[None].to(DEV) * 2 - 1, torch.from_numpy(gt).permute(2, 0, 1)[None].to(DEV) * 2 - 1))
        rows.append(dict(path=Path(R.fr[k]["path"]).name, psnr=nvs.psnr(pred, gt), ssim=nvs.ssim(pred, gt), lpips=lv, render_s=dt))
        if k < 3:
            rows[-1]["_img"] = (pred * 255).astype(np.uint8)
    return rows


@torch.no_grad()
def geometry(p, R, sim, n_img, tree, region, survey_pts):
    P = []
    for k in range(0, len(R.fr), max(1, len(R.fr) // n_img)):
        vm, K, w, h = view(R, k); img, alpha, _ = render(p, vm, K, w, h, 3, mode="RGB+ED")
        dep = img[0, ::8, ::8, 3]; a = alpha[0, ::8, ::8, 0]
        v, u = torch.meshgrid(torch.arange(0, h, 8, device=DEV), torch.arange(0, w, 8, device=DEV), indexing="ij")
        x = torch.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], torch.ones_like(dep)], -1) * dep[..., None]   # z-depth
        Xw = (x.reshape(-1, 3) @ R.Ct[k][:3, :3].T + R.Ct[k][:3, 3]).cpu().numpy() * R.norm[1] + R.norm[0]
        P.append(Xw[(a.reshape(-1) > 0.5).cpu().numpy()])
    P = np.concatenate(P); s, Rm, t = sim; Pw = s * P @ Rm.T + t; keep = region(Pw)
    return nvs.survey_scores(Pw[keep], tree, survey_pts=survey_pts) | dict(points_before_region=int(len(Pw)), kept=int(keep.sum())), Pw[keep]


def main(out, smoke):
    from skimage.metrics import structural_similarity
    from recon3d.runrec import RunRecord
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True); steps = 300 if smoke else 5000
    with RunRecord(out, dict(smoke=smoke, steps=steps, strategy="DefaultStrategy", sh=3), []) as rec:
        log = lambda *a: print(*a, flush=True)
        G1, G2 = g_checks(); log("G1", G1); log("G2", G2)
        fr = nvs.frames(); sp = nvs.split(fr)
        a = np.asarray(Image.open(sp["in_seq"][0]["path"]), float) / 255; b = np.asarray(Image.open(sp["in_seq"][1]["path"]), float) / 255
        s1, s2 = nvs.ssim(a, b), structural_similarity(a, b, gaussian_weights=True, sigma=1.5, use_sample_covariance=True, data_range=1.0, channel_axis=2)
        N2 = dict(ours=s1, skimage=float(s2), PASS=bool(abs(s1 - s2) < 1e-9)); log("N2", N2)
        sim, N3 = nvs.to_survey(fr); N3["PASS"] = bool(N3["rms_m"] < 0.05); log("N3", N3)
        tree, region, sub = survey_region(sp["train"], sim); N5, N6 = chain_checks(fr, sim, tree, region); log("N5", N5); log("N6", N6)
        C = np.array([f["c2w"][:3, 3] for f in sp["train"]]); norm = (C.mean(0), float(np.abs(C - C.mean(0)).max()))
        R = Rays(sp["train"], norm); Cn = R.Ct[:, :3, 3]; scene_scale = float((Cn - Cn.mean(0)).norm(dim=1).max()) * 1.1
        p, hist, G3 = train(R, steps, log, scene_scale, fr)
        lp = nvs.lpips_model(DEV); res = dict(G1=G1, G2=G2, G3=G3, N2=N2, N3=N3, N5=N5, N6=N6, history=hist, gaussians=int(len(p["means"])), scene_scale=scene_scale)
        for name in ("in_seq", "out_seq"):
            rows = evaluate(p, sp[name], norm, lp, 3 if smoke else None)
            for k, r in enumerate(rows):
                if "_img" in r:
                    Image.fromarray(r.pop("_img")).save(out / f"{name}_{k}.jpg", quality=90)
            res[name] = dict(images=len(rows), expected=3 if smoke else len(sp[name]), psnr=float(np.mean([r["psnr"] for r in rows])),
                             ssim=float(np.mean([r["ssim"] for r in rows])), lpips=float(np.mean([r["lpips"] for r in rows])),
                             render_s_median=float(np.median([r["render_s"] for r in rows])), rows=rows)
            log(name, {k: v for k, v in res[name].items() if k != "rows"})
        res["N4"] = dict(PASS=bool(all(res[k]["images"] == res[k]["expected"] for k in ("in_seq", "out_seq"))))
        geo, Pk = geometry(p, R, sim, 20 if smoke else len(R.fr), tree, region, sub); res["geometry"] = geo; log("geometry", geo)
        np.save(out / "points.npy", Pk[::max(1, len(Pk) // 2_000_000)].astype(np.float32))
        torch.save({k: v.detach().cpu() for k, v in p.items()}, out / "gaussians.pt")
        res["PASS"] = bool(G1["b"]["PASS"] and all(res[k]["PASS"] for k in ("G2", "G3", "N2", "N3", "N4", "N5", "N6")))
        (out / "splat.json").write_text(json.dumps(res, indent=1)); log("PASS", res["PASS"])


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
