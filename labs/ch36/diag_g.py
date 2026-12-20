"""Cause test for the smoke run's G1 and G2 failures (labs/ch36/splat.py).

    python -W error -m labs.ch36.diag_g OUT_JSON

Smoke run: G1 max |render - model| = 0.00388 (criterion 1e-3), peak 0.8000 exact; G2 expected depth 6.2500 m at the
centre pixel, where z = 5 m.

Hypotheses and their rules, written before this script ran:
 H1 (G1) gsplat skips a Gaussian at a pixel where its alpha is below 1/255 (the 3DGS rasteriser does, Kerbl et al.
    2023), so the model differs there by up to 1/255 = 0.00392. Supported if, on the same render, the largest
    difference over pixels whose modelled alpha is at least 1/255 + 1e-4 is below 1e-4, every pixel whose modelled
    alpha is below 1/255 - 1e-4 renders as exactly 0, and the largest difference over all pixels is at most 1/255.
 H2 (G2) render mode "ED" already divides the accumulated depth by the accumulated alpha, and g_checks divided once
    more (5 / 0.8 = 6.25). Supported if the ED value at the centre pixel is 5 within 1e-4 m and the "D" render
    divided by alpha there is also 5 within 1e-4 m.
Result (runs/ch36/diag_g.json): H1 supported (largest difference 7.3e-8 where the modelled alpha is at least 1/255,
render exactly 0 below it, 0.00388 overall); H2 supported (ED 5.0000 m, D / alpha 5.0000 m, alpha 0.8).
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from gsplat import rasterization


def main(out):
    dev = "cuda"; f, s, z, op, n = 500.0, 0.1, 5.0, 0.8, 201
    args = (torch.tensor([[0, 0, z]], device=dev), torch.tensor([[1.0, 0, 0, 0]], device=dev), torch.full((1, 3), s, device=dev),
            torch.tensor([op], device=dev), torch.ones(1, 3, device=dev), torch.eye(4, device=dev)[None],
            torch.tensor([[[f, 0, n / 2], [0, f, n / 2], [0, 0, 1]]], device=dev), n, n)
    img, a, _ = rasterization(*args, render_mode="RGB+ED", packed=False); dimg, da, _ = rasterization(*args, render_mode="RGB+D", packed=False)
    I = img[0, ..., 0].cpu().double().numpy(); v, u = np.mgrid[0:n, 0:n] + 0.5
    T = op * np.exp(-((u - n / 2) ** 2 + (v - n / 2) ** 2) / (2 * ((f * s / z) ** 2 + 0.3))); e = np.abs(I - T)
    hi, lo = T >= 1 / 255 + 1e-4, T < 1 / 255 - 1e-4
    H1 = dict(max_diff_above=float(e[hi].max()), max_render_below=float(I[lo].max()), max_diff_all=float(e.max()))
    H1["supported"] = bool(H1["max_diff_above"] < 1e-4 and H1["max_render_below"] == 0.0 and H1["max_diff_all"] <= 1 / 255)
    c = n // 2; ed = float(img[0, c, c, 3]); d_over_a = float(dimg[0, c, c, 3] / da[0, c, c, 0])
    H2 = dict(ed=ed, d_over_alpha=d_over_a, alpha=float(a[0, c, c, 0]), supported=bool(abs(ed - z) < 1e-4 and abs(d_over_a - z) < 1e-4))
    r = dict(H1=H1, H2=H2); print(r); Path(out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
