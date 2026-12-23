"""Renders that already exist, made fit for the page: the ground taken out, both themes, equal sizes. Nothing is drawn in.

    python docs/tools/pictures.py      writes assets/front/map{,-dark}.webp           the map of the front page, from Figure 1.1
                                              assets/ch01/fig1-1-{tls,fused}-{light,dark}.webp   Figure 1.1 without its pale box
                                              assets/ch19/fail-N-even.webp                       the eight failures on one format

A render stands on a plain light ground. Pixels of that ground become transparent; at the rim, where a pixel mixes map and
ground, the ground is taken out by its share. Mid-tones are lifted, more on the dark theme, where shadows would sink into
the page. The pictures of Chapter 19 keep their light ground: their colour scale runs from light to dark and would lose its far end.
"""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter

A = Path(__file__).resolve().parents[1] / "assets"


def cut(path, rows=slice(None)):
    """(colour, alpha) of a render on a plain ground. Only pixels within 3 px of the ground can be part transparent."""
    im = np.asarray(Image.open(path).convert("RGB"), float)[rows] / 255
    ground = np.median(im[:40].reshape(-1, 3), 0); lum = im.mean(2) / ground.mean()
    rim = binary_dilation(np.abs(im - ground).max(2) < .03, iterations=3)
    alpha = np.where(rim, np.clip((1 - lum) / .4, 0, 1), 1.0); alpha[alpha < .05] = 0           # the map is darker than 0.6 of the ground
    solid = (alpha == 1).astype(float); w = gaussian_filter(solid, 2)                            # a rim pixel takes the colour of the map beside it,
    near = np.stack([gaussian_filter(im[..., k] * solid, 2) for k in range(3)], -1) / np.maximum(w, 1e-3)[..., None]
    alone = (im - (1 - alpha[..., None]) * ground) / np.maximum(alpha[..., None], .05)           # or, far from solid map, its own without the ground
    return np.clip(np.where(alpha[..., None] == 1, im, np.where(w[..., None] > .02, near, alone)), 0, 1), alpha


def write(colour, alpha, path, size, gamma, gain, quality=55):
    rgb = np.clip(gain * colour ** gamma, 0, 1)
    p = Image.fromarray((np.dstack([rgb * alpha[..., None], alpha]) * 255 + .5).astype(np.uint8), "RGBA")
    p = np.asarray(p.resize(size, Image.LANCZOS), float) / 255                                   # scaled with premultiplied colour: no fringe
    q = np.dstack([np.clip(p[..., :3] / np.maximum(p[..., 3:], 1 / 255), 0, 1), p[..., 3]])
    path.parent.mkdir(exist_ok=True); Image.fromarray((q * 255 + .5).astype(np.uint8), "RGBA").save(path, quality=quality, alpha_quality=60, method=6)
    print(path.relative_to(A), size, path.stat().st_size // 1024, "KB")


def even(src, dst, size=(1000, 1120), margin=16):
    """The drawing without its empty border, centred at the largest size that fits a common format."""
    im = Image.open(src).convert("RGB"); a = np.asarray(im, int); ground = a[3, 3]; there = np.argwhere(np.abs(a - ground).max(2) > 12)
    (y0, x0), (y1, x1) = there.min(0), there.max(0) + 1; im = im.crop((x0, y0, x1, y1)); k = min((size[0] - 2 * margin) / im.width, (size[1] - 2 * margin) / im.height)
    im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS); o = Image.new("RGB", size, tuple(int(v) for v in ground))
    o.paste(im, ((size[0] - im.width) // 2, size[1] - margin - im.height)); o.save(dst, quality=80, method=6); print(dst.relative_to(A), size, dst.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    c, a = cut(A / "ch01/fig1-1-fused.webp", slice(130, 1130))
    write(c, a, A / "front/map.webp", (1656, 828), .80, 1.0); write(c, a, A / "front/map-dark.webp", (1656, 828), .62, 1.08)
    for n, light, dark in (("tls", .95, .72), ("fused", .80, .62)):
        c, a = cut(A / f"ch01/fig1-1-{n}.webp")
        for theme, g in (("light", light), ("dark", dark)):
            write(c, a, A / f"ch01/fig1-1-{n}-{theme}.webp", (1656, 1035), g, 1.0 if theme == "light" else 1.05, 60)
    for k in range(1, 9):
        even(A / f"ch19/fail-{k}.webp", A / f"ch19/fail-{k}-even.webp")
