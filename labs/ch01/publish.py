"""Turn the Blender renders of a run into the web images of Chapter 1.

Usage: python -m labs.ch01.publish RUN_DIR OUT_DIR

Each render has a transparent background. It is laid on the page colour (#fcfbf8) and saved as WebP. Panels that are
shown side by side (Figures 1.2 and 1.3) share one crop: the box around every pixel any of them covers, plus 3 %.
The TSDF slice of Figure 1.2 is a plain image, not a render, and is copied without loss.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PAPER = (252, 251, 248, 255)


def flat(im):
    bg = Image.new("RGBA", im.size, PAPER); bg.alpha_composite(im)
    return bg.convert("RGB")


def joint_crop(ims, pad=0.03):
    m = np.zeros(ims[0].size[::-1], bool)
    for im in ims:
        m |= np.asarray(im)[..., 3] > 8
    ys, xs = np.nonzero(m); W, H = ims[0].size; p = int(pad * W)
    return max(xs.min() - p, 0), max(ys.min() - p, 0), min(xs.max() + p, W), min(ys.max() + p, H)


def panels(fig, out, names, src, dst, width, quality):
    ims = [Image.open(fig / src.format(n)).convert("RGBA") for n in names]
    box = joint_crop(ims)
    for n, im in zip(names, ims):
        im = im.crop(box); h = round(im.size[1] * width / im.size[0])
        flat(im).resize((width, h), Image.Resampling.LANCZOS).save(out / dst.format(n), quality=quality, method=6)
        print(dst.format(n), width, h)


def main(run, out):
    fig = Path(run) / "fig"; out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for n in ("tls", "fused"):
        flat(Image.open(fig / f"site_{n}.png").convert("RGBA")).resize((2000, 1250), Image.Resampling.LANCZOS).save(
            out / f"fig1-1-{n}.webp", quality=86, method=6)
        print(f"fig1-1-{n}.webp 2000 1250")
    panels(fig, out, ("points", "occ", "tsdf", "mesh"), "facade_{}.png", "fig1-2-{}.webp", 1000, 88)
    panels(fig, out, ("single", "deskew"), "sweep_{}.png", "fig1-3-{}.webp", 1400, 88)
    # the TSDF slice seen from above, turned 180 degrees so that it is seen from the same side as the panels (wall at the
    # top, the bush on the left). Lossless: one voxel is a block of 8 x 8 pixels.
    Image.open(fig / "facade_slice.png").transpose(Image.Transpose.ROTATE_180).save(out / "fig1-2-slice.webp", lossless=True)
    print("fig1-2-slice.webp 1280 880")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
