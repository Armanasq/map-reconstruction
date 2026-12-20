"""Chapter 35: a neural radiance field with a hash-grid encoding, written out in PyTorch, trained on the dataset's
novel-view benchmark for Keble College 04 (labs/ch35/nvs.py).

    python -W error -m labs.ch35.nerf OUT_DIR [--smoke]          (the gs environment: torch 2.11 with CUDA)

Model, following Instant-NGP (Mueller et al. 2022) and nerfacto (Tancik et al. 2023) in its parts:
 - scene: camera centres scaled into [-1, 1]; points beyond radius 1 contracted to radius 2 as in mip-NeRF 360
   (Barron et al. 2022): x -> (2 - 1/|x|) x/|x|
 - encoding: 16 levels of a 3-D hash grid, 2 features each, table size 2^19, resolutions 16 to 4096 over [-2, 2]
 - density: a 64-wide MLP with one hidden layer on the encoding, exp activation; colour: a 64-wide MLP with two hidden
   layers on the density features, spherical harmonics of the view direction (degree 3) and a 16-D per-image
   appearance code (brightness differences between images, Martin-Brualla et al. 2021); test images use the mean code, as nerfacto
 - rendering: quadrature of the volume rendering equation (Max 1995; Mildenhall et al. 2020) with 64 samples spaced
   uniformly in disparity, then 64 more drawn from their weights (no gradient through the first pass); loss is the
   mean squared RGB error of the second pass
 - training: 4,096 rays per step, Adam (lr 1e-2 for the grid, 1e-3 for the MLPs, exponential decay by 10 over the
   run), 5,000 steps as in the benchmark paper
Geometry: the expected depth of every 8th pixel (both directions) of each training image, moved to the survey frame
with nvs.to_survey, kept if it falls inside the survey's footprint (a 1 m cell holding survey points, and within 1 m
of the cell's height range), the region filter of Tao et al. (2025, p. 851). Scored at 5 and 10 cm: precision
against the survey; recall of the survey points within 25 m (horizontally) of a training camera.

Answerability, before the first run. The paper's numbers on these images (Table 5, in-sequence): nerfacto 21.10 dB
PSNR, splatfacto 20.47; an implementation within a few dB is a working NeRF. The survey resolves 5 cm, and the
paper's nerfacto cloud has a precision of 0.418 there (Table 4), against 0.766 for OpenMVS, so geometric differences
of 0.1 are measurable.

Checks, written before the first run:
 N1 (known answer, closed form) our renderer, given a constant density sigma = 2 between depths 1 and 2 and zero
    elsewhere, with 1,024 samples per ray: opacity within 1e-3 of 1 - exp(-2), and expected depth (normalised by
    opacity) within 1e-3 of 1 + 1/2 - exp(-2)/(1 - exp(-2)) = 1.3435
 N2 (independent second implementation) nvs.ssim equals skimage's structural_similarity (Gaussian weights, sigma
    1.5, sample covariance) within 1e-9 on two benchmark images
 N3 (independent: the reference trajectory) the benchmark's camera centres align to the reference's with an RMS
    below 5 cm
 N4 (accounting) every in-sequence and out-of-sequence image is rendered and scored
 N5 (independent reconstruction through the same chain) the benchmark's COLMAP sparse points, aligned to the survey by
    their own cameras (labs/ch35/prep_sparse.py), fall inside the region filter for at least 90 % and lie a median
    below 5 cm from the survey
 N6 (convention) the benchmark's camera rotations, mapped by the similarity, differ from the reference camera
    rotations by a median below 0.5 deg
History: N5 and N6 were added after the smoke run, whose 300-step field put only 3,553 of 177,625 depth points
inside the region (median 0.56 m from the survey). A first look at both quantities (96.7 %, 3.9 cm; 0.31 deg) was
taken before the criteria were written; they test the scoring chain, not the field, and stay in for the full run.
Predictions (not checks): in-sequence PSNR within 2 dB of 21.10; out-of-sequence below in-sequence; geometric
precision at 5 cm below the paper's OpenMVS (0.766).
SMOKE (--smoke): 300 steps, 3 test images per set, geometry from 20 training images.
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from labs.ch35 import nvs

DEV = "cuda"; L, F, T2, NMIN, NMAX = 16, 2, 19, 16, 4096; APP = 16


# ---------------------------------------------------------------- the field
class HashGrid(torch.nn.Module):
    def __init__(self):
        super().__init__()
        b = math.exp((math.log(NMAX) - math.log(NMIN)) / (L - 1)); self.res = [int(NMIN * b ** l) for l in range(L)]
        self.T = 2 ** T2; self.tab = torch.nn.Parameter(torch.empty(L, self.T, F).uniform_(-1e-4, 1e-4))
        self.register_buffer("P", torch.tensor([1, 2654435761, 805459861], dtype=torch.int64))
        self.register_buffer("C", torch.tensor([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)], dtype=torch.int64))

    def forward(self, x):                                   # x in [0, 1]^3, (N, 3)
        out = []
        for l, r in enumerate(self.res):
            p = x * r; p0 = torch.floor(p).long(); w = p - p0                   # (N, 3)
            c = p0[:, None] + self.C[None]                                       # (N, 8, 3)
            if (r + 1) ** 3 <= self.T:
                idx = (c[..., 0] * (r + 1) + c[..., 1]) * (r + 1) + c[..., 2]
            else:
                idx = (c[..., 0] * self.P[0]) ^ (c[..., 1] * self.P[1]) ^ (c[..., 2] * self.P[2])
            idx = idx % self.T
            ww = torch.where(self.C[None].bool(), w[:, None], 1 - w[:, None]).prod(-1)   # (N, 8)
            out.append((self.tab[l][idx] * ww[..., None]).sum(1))
        return torch.cat(out, -1)


def sh3(d):
    x, y, z = d.unbind(-1)
    return torch.stack([torch.full_like(x, 0.28209479), -0.48860251 * y, 0.48860251 * z, -0.48860251 * x,
                        1.09254843 * x * y, -1.09254843 * y * z, 0.31539157 * (2 * z * z - x * x - y * y), -1.09254843 * x * z,
                        0.54627421 * (x * x - y * y), -0.59004359 * y * (3 * x * x - y * y), 2.89061144 * x * y * z,
                        -0.45704580 * y * (4 * z * z - x * x - y * y), 0.37317633 * z * (2 * z * z - 3 * x * x - 3 * y * y),
                        -0.45704580 * x * (4 * z * z - x * x - y * y), 1.44530572 * z * (x * x - y * y),
                        -0.59004359 * x * (x * x - 3 * y * y)], -1)


class Field(torch.nn.Module):
    def __init__(self, n_images):
        super().__init__()
        self.grid = HashGrid()
        self.sig = torch.nn.Sequential(torch.nn.Linear(L * F, 64), torch.nn.ReLU(), torch.nn.Linear(64, 16))
        self.rgb = torch.nn.Sequential(torch.nn.Linear(15 + 16 + APP, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(),
                                       torch.nn.Linear(64, 3))
        self.app = torch.nn.Embedding(n_images, APP); torch.nn.init.zeros_(self.app.weight)

    def density(self, x):
        h = self.sig(self.grid((contract(x) + 2) / 4)); return torch.exp(h[:, :1].clamp(max=15)), h[:, 1:]

    def forward(self, x, d, code):
        s, h = self.density(x)
        c = torch.sigmoid(self.rgb(torch.cat([h, sh3(d), code], -1))); return s[:, 0], c


def contract(x):
    n = x.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    return torch.where(n <= 1, x, (2 - 1 / n) * x / n)


# ---------------------------------------------------------------- rendering
def composite(sigma, rgb, t):
    """Quadrature of the volume rendering equation. sigma (R, S), rgb (R, S, 3), t (R, S+1) bin edges."""
    delta = t[:, 1:] - t[:, :-1]; a = 1 - torch.exp(-sigma * delta)
    T = torch.cumprod(torch.cat([torch.ones_like(a[:, :1]), 1 - a[:, :-1] + 1e-10], 1), 1); w = a * T
    mid = 0.5 * (t[:, 1:] + t[:, :-1])
    return (w[..., None] * rgb).sum(1), w.sum(1), (w * mid).sum(1), w


def sample_pdf(edges, w, n, rng):
    """n samples from the piecewise-constant pdf of weights w over bins with edges (R, S+1)."""
    p = w + 1e-5; p = p / p.sum(1, keepdim=True); cdf = torch.cat([torch.zeros_like(p[:, :1]), torch.cumsum(p, 1)], 1)
    u = torch.rand(w.shape[0], n, device=w.device, generator=rng)
    i = torch.searchsorted(cdf, u, right=True).clamp(1, cdf.shape[1] - 1)
    c0, c1 = cdf.gather(1, i - 1), cdf.gather(1, i); e0, e1 = edges.gather(1, i - 1), edges.gather(1, i)
    return e0 + (u - c0) / (c1 - c0).clamp(min=1e-9) * (e1 - e0)


def render(field, o, d, code, rng, near=0.02, far=1e3, n0=64, n1=64, train=True):
    R = o.shape[0]; s = torch.linspace(0, 1, n0 + 1, device=o.device)[None].expand(R, -1)
    if train:
        s = s + (torch.rand(R, 1, device=o.device, generator=rng) - 0.5) / n0 * torch.tensor([0] + [1] * (n0 - 1) + [0], device=o.device)
    t0 = 1 / (1 / near * (1 - s) + 1 / far * s)                                  # uniform in disparity
    with torch.no_grad():
        mid = 0.5 * (t0[:, 1:] + t0[:, :-1]); x = o[:, None] + mid[..., None] * d[:, None]
        sg, _ = field.density(x.reshape(-1, 3)); sg = sg.reshape(R, n0)
        _, _, _, w = composite(sg, torch.zeros(R, n0, 3, device=o.device), t0)
        t1 = sample_pdf(t0, w, n1, rng)
        t = torch.sort(torch.cat([t0, t1], 1), 1)[0]
    mid = 0.5 * (t[:, 1:] + t[:, :-1]); S = mid.shape[1]; x = o[:, None] + mid[..., None] * d[:, None]
    sg, c = field(x.reshape(-1, 3), d[:, None].expand(-1, S, -1).reshape(-1, 3), code[:, None].expand(-1, S, -1).reshape(-1, APP))
    return composite(sg.reshape(R, S), c.reshape(R, S, 3), t)


def n1_check():
    """Closed-form known answer: constant density 2 between depths 1 and 2."""
    t = torch.linspace(0, 3, 1025, dtype=torch.float64)[None]; mid = 0.5 * (t[:, 1:] + t[:, :-1])
    sig = torch.where((mid > 1) & (mid < 2), 2.0, 0.0); _, acc, dep, _ = composite(sig, torch.zeros(1, 1024, 3, dtype=torch.float64), t)
    acc, dep = float(acc), float(dep / acc); A = 1 - math.exp(-2); D = 1 + 0.5 - math.exp(-2) / A
    return dict(opacity=acc, opacity_true=A, depth=dep, depth_true=D, PASS=bool(abs(acc - A) < 1e-3 and abs(dep - D) < 1e-3))


# ---------------------------------------------------------------- data on the GPU
class Rays:
    def __init__(self, fr, norm, down=1):
        self.fr, self.norm = fr, norm; ims, self.K, self.c2w = [], [], []
        for f in fr:
            im = Image.open(f["path"]).convert("RGB")
            if down > 1:
                im = im.resize((f["w"] // down, f["h"] // down), Image.BILINEAR)
            ims.append(torch.from_numpy(np.array(im))); K = f["K"].copy(); K[:2] /= down; self.K.append(K); self.c2w.append(f["c2w"])
        H, W = max(i.shape[0] for i in ims), max(i.shape[1] for i in ims)          # cameras differ (534, 539 px)
        self.hw = torch.tensor([i.shape[:2] for i in ims], device=DEV)
        self.img = torch.stack([torch.nn.functional.pad(i, (0, 0, 0, W - i.shape[1], 0, H - i.shape[0])) for i in ims]).to(DEV)
        self.Kt = torch.tensor(np.array(self.K), dtype=torch.float32, device=DEV)
        c2w = np.array(self.c2w); c2w[:, :3, 3] = (c2w[:, :3, 3] - norm[0]) / norm[1]
        self.Ct = torch.tensor(c2w, dtype=torch.float32, device=DEV)

    def rays(self, i, v, u):
        K, C = self.Kt[i], self.Ct[i]
        d = torch.stack([(u + 0.5 - K[:, 0, 2]) / K[:, 0, 0], (v + 0.5 - K[:, 1, 2]) / K[:, 1, 1], torch.ones_like(u, dtype=torch.float32)], -1)
        d = (C[:, :3, :3] @ d[..., None])[..., 0]; n = d.norm(dim=-1, keepdim=True)
        return C[:, :3, 3], d / n, n[:, 0]                                       # origin, unit direction, |d| (for z-depth)

    def batch(self, n, rng):
        i = torch.randint(0, len(self.fr), (n,), device=DEV, generator=rng)
        v = (torch.rand(n, device=DEV, generator=rng) * self.hw[i, 0]).long(); u = (torch.rand(n, device=DEV, generator=rng) * self.hw[i, 1]).long()
        o, d, _ = self.rays(i, v.float(), u.float()); return i, o, d, self.img[i, v, u].float() / 255


@torch.no_grad()
def render_image(field, R, k, code, rng, chunk=16384, step=1):
    h, w = int(R.hw[k, 0]), int(R.hw[k, 1])
    v, u = torch.meshgrid(torch.arange(0, h, step, device=DEV), torch.arange(0, w, step, device=DEV), indexing="ij")
    v, u = v.reshape(-1).float(), u.reshape(-1).float(); i = torch.full_like(v, k, dtype=torch.long); rgb, acc, dep = [], [], []
    for a in range(0, len(v), chunk):
        o, d, n = R.rays(i[a:a + chunk], v[a:a + chunk], u[a:a + chunk])
        c, op, dp, _ = render(field, o, d, code.expand(len(o), -1), rng, train=False); rgb.append(c); acc.append(op); dep.append(dp)
    hh, ww = len(range(0, h, step)), len(range(0, w, step))
    return torch.cat(rgb).reshape(hh, ww, 3), torch.cat(acc).reshape(hh, ww), torch.cat(dep).reshape(hh, ww)


def train(Rtr, steps, rng, log):
    field = Field(len(Rtr.fr)).to(DEV)
    opt = torch.optim.Adam([dict(params=field.grid.parameters(), lr=1e-2), dict(params=list(field.sig.parameters()) + list(field.rgb.parameters()) + list(field.app.parameters()), lr=1e-3)], eps=1e-15)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 ** (s / steps)); t0 = time.time(); hist = []
    for s in range(steps):
        i, o, d, y = Rtr.batch(4096, rng); c, _, _, _ = render(field, o, d, field.app(i), rng)
        loss = torch.mean((c - y) ** 2); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if s % 100 == 0 or s == steps - 1:
            lv = loss.item(); hist.append((s, lv, time.time() - t0)); log(f"step {s} loss {lv:.5f} psnr {-10 * math.log10(lv):.2f} {time.time() - t0:.0f}s")
    return field, hist


def evaluate(field, fr, norm, rng, lp, n=None):
    R = Rays(fr if n is None else fr[:n], norm); code = None; rows = []
    for k, f in enumerate(R.fr):
        code = field.app.weight.mean(0, keepdim=True)
        c, _, _ = render_image(field, R, k, code, rng); pred = c.clamp(0, 1).cpu().numpy()
        gt = R.img[k, :int(R.hw[k, 0]), :int(R.hw[k, 1])].float().cpu().numpy() / 255
        with torch.no_grad():
            lv = float(lp(torch.from_numpy(pred).permute(2, 0, 1)[None].to(DEV) * 2 - 1, torch.from_numpy(gt).permute(2, 0, 1)[None].to(DEV) * 2 - 1))
        rows.append(dict(path=Path(f["path"]).name, psnr=nvs.psnr(pred, gt), ssim=nvs.ssim(pred, gt), lpips=lv))
        if k < 3:
            rows[-1]["_img"] = (pred * 255).astype(np.uint8)
    return rows


def geometry(field, Rtr, sim, norm, rng, n_img, tree, region, survey_pts):
    P = []
    for k in range(0, len(Rtr.fr), max(1, len(Rtr.fr) // n_img)):
        _, acc, dep = render_image(field, Rtr, k, field.app.weight[k:k + 1], rng, step=8)
        v, u = torch.meshgrid(torch.arange(0, int(Rtr.hw[k, 0]), 8, device=DEV), torch.arange(0, int(Rtr.hw[k, 1]), 8, device=DEV), indexing="ij")
        i = torch.full_like(v.reshape(-1), k); o, d, _ = Rtr.rays(i, v.reshape(-1).float(), u.reshape(-1).float())
        x = (o + d * (dep.reshape(-1) / acc.reshape(-1).clamp(min=1e-6))[:, None]).cpu().numpy() * norm[1] + norm[0]
        P.append(x[acc.reshape(-1).cpu().numpy() > 0.5])
    P = np.concatenate(P); s, R, t = sim; Pw = s * P @ R.T + t
    keep = region(Pw); return nvs.survey_scores(Pw[keep], tree, survey_pts=survey_pts) | dict(points_before_region=int(len(Pw)), kept=int(keep.sum())), Pw[keep]


def survey_region(fr_train, sim):
    from scipy.spatial import cKDTree
    from recon3d import spires as SP
    from recon3d.pcd import read_pcd, xyz
    G = xyz(read_pcd(SP.tls_path("kb04"))).astype(np.float64); s, R, t = sim
    C = s * np.array([f["c2w"][:3, 3] for f in fr_train]) @ R.T + t
    near = cKDTree(C[:, :2]).query(G[:, :2], k=1, distance_upper_bound=25.0)[0] < 25.0
    cell = np.floor(G[:, :2]).astype(np.int64); key = cell[:, 0] * 100003 + cell[:, 1]
    o = np.argsort(key); ks, first = np.unique(key[o], return_index=True); zmin = np.minimum.reduceat(G[o, 2], first); zmax = np.maximum.reduceat(G[o, 2], first)
    def region(P):
        c = np.floor(P[:, :2]).astype(np.int64); k = c[:, 0] * 100003 + c[:, 1]; j = np.searchsorted(ks, k); j = np.clip(j, 0, len(ks) - 1)
        return (ks[j] == k) & (P[:, 2] >= zmin[j] - 1) & (P[:, 2] <= zmax[j] + 1)
    tree = cKDTree(G); sub = G[near][::20]                                         # survey points for recall (every 20th)
    return tree, region, sub


def chain_checks(fr, sim, tree, region):
    from recon3d import spires as SP
    from scipy.spatial.transform import Rotation
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); cams = np.load(nvs.ROOT / "sparse_cams.npy"); C, G = [], []
    for t, c, *x in cams:
        W = SP.interp(ts, T, [t])[0] @ SP.T_BASE_LIDAR @ np.linalg.inv(SP.T_CAM_LIDAR[int(c)])
        if np.isfinite(W).all():
            C.append(x); G.append(W[:3, 3])
    s, R, t = nvs.umeyama(np.array(C), np.array(G)); X = s * np.load(nvs.ROOT / "sparse_points.npy") @ R.T + t
    k = region(X); d = tree.query(X[k], k=1, distance_upper_bound=5)[0]
    N5 = dict(cameras=len(C), points=int(len(X)), in_region=float(k.mean()), median_m=float(np.median(d)), within_5cm=float(np.mean(d < 0.05)))
    N5["PASS"] = bool(N5["in_region"] >= 0.9 and N5["median_m"] < 0.05)
    s2, R2, _ = sim; e = []
    for f in fr:
        W = SP.interp(ts, T, [f["t"]])[0] @ SP.T_BASE_LIDAR @ np.linalg.inv(SP.T_CAM_LIDAR[f["cam"]])
        if np.isfinite(W).all():
            e.append(np.degrees(np.linalg.norm(Rotation.from_matrix(W[:3, :3].T @ R2 @ f["c2w"][:3, :3]).as_rotvec())))
    return N5, dict(images=len(e), median_deg=float(np.median(e)), max_deg=float(np.max(e)), PASS=bool(np.median(e) < 0.5))


def main(out, smoke):
    from skimage.metrics import structural_similarity

    from recon3d.runrec import RunRecord
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True)
    steps = 300 if smoke else 5000
    with RunRecord(out, dict(smoke=smoke, steps=steps, L=L, F=F, T=2 ** T2, rays=4096, samples=(64, 64), app=APP), []) as rec:
        log = lambda *a: print(*a, flush=True)
        N1 = n1_check(); log("N1", N1)
        fr = nvs.frames(); sp = nvs.split(fr)
        a = np.asarray(Image.open(sp["in_seq"][0]["path"]), float) / 255; b = np.asarray(Image.open(sp["in_seq"][1]["path"]), float) / 255
        s1, s2 = nvs.ssim(a, b), structural_similarity(a, b, gaussian_weights=True, sigma=1.5, use_sample_covariance=True, data_range=1.0, channel_axis=2)
        N2 = dict(ours=s1, skimage=float(s2), PASS=bool(abs(s1 - s2) < 1e-9)); log("N2", N2)
        sim, N3 = nvs.to_survey(fr); N3["PASS"] = bool(N3["rms_m"] < 0.05); log("N3", N3)
        tree, region, sub = survey_region(sp["train"], sim)
        N5, N6 = chain_checks(fr, sim, tree, region); log("N5", N5); log("N6", N6)
        C = np.array([f["c2w"][:3, 3] for f in sp["train"]]); norm = (C.mean(0), float(np.abs(C - C.mean(0)).max()))
        torch.manual_seed(35); rng = torch.Generator(device=DEV); rng.manual_seed(35)
        Rtr = Rays(sp["train"], norm); log("train images", len(Rtr.fr), Rtr.img.shape)
        field, hist = train(Rtr, steps, rng, log)
        lp = nvs.lpips_model(DEV); res = dict(N1=N1, N2=N2, N3=N3, history=hist)
        for name in ("in_seq", "out_seq"):
            rows = evaluate(field, sp[name], norm, rng, lp, 3 if smoke else None)
            for k, r in enumerate(rows):
                if "_img" in r:
                    Image.fromarray(r.pop("_img")).save(out / f"{name}_{k}.jpg", quality=90)
            res[name] = dict(images=len(rows), expected=3 if smoke else len(sp[name]), psnr=float(np.mean([r["psnr"] for r in rows])),
                             ssim=float(np.mean([r["ssim"] for r in rows])), lpips=float(np.mean([r["lpips"] for r in rows])), rows=rows)
            log(name, {k: v for k, v in res[name].items() if k != "rows"})
        res["N4"] = dict(PASS=bool(all(res[k]["images"] == res[k]["expected"] for k in ("in_seq", "out_seq"))))
        geo, Pk = geometry(field, Rtr, sim, norm, rng, 20 if smoke else len(Rtr.fr), tree, region, sub); res["geometry"] = geo; log("geometry", geo)
        np.save(out / "points.npy", Pk[::max(1, len(Pk) // 2_000_000)].astype(np.float32))
        torch.save(field.state_dict(), out / "field.pt")
        res.update(N5=N5, N6=N6); res["PASS"] = bool(N1["PASS"] and N2["PASS"] and N3["PASS"] and res["N4"]["PASS"] and N5["PASS"] and N6["PASS"])
        (out / "nerf.json").write_text(json.dumps(res, indent=1)); log("PASS", res["PASS"])


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
