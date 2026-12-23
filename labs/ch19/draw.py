"""Chapter 19: the pictures of the first page, of Section 19.5 and the film of Section 19.4, each for the light and the dark page.

    python -m labs.ch19.cells RUNS_DIR --draw ASSETS_DIR           mesh{,-dark}.webp, mesh-cells{,-dark}.webp, cell-N{,-dark}.webp
    FFMPEG=<ffmpeg> python -m labs.ch19.draw ASSETS_DIR SWEEPS     grow{,-dark}.mp4 and their first pictures from grow.webp, which labs.ch19.grow drew

The first command draws what labs.ch19.cells measured. The ground of a picture is transparent. On the dark page the shading by the normal goes less deep, so that
the far end of the colour scale stays visible. The film is made of the finished frames of grow.webp: the light ground is taken out and the time of the walk is
written in; SWEEPS is the number of sweeps of the walk (6825, 10 per second, one frame every 171).
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager
from matplotlib.colors import to_rgb
import labs.ch19.render as R
from labs.ch01.chart import SEQ_BLUE

GROUND = dict(light="#ffffff", dark="#161616"); INK = dict(light="#161616", dark="#e4e2dd"); LOST = dict(light="#d1551a", dark="#f08a4c")
SUFFIX = dict(light="", dark="-dark")


def arrays(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def font(px):
    return ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), px)


def layer(P, C, Rk, box, px):
    """The points as an RGBA picture: what is the same on a black and on a white ground is drawn, the rest is transparent."""
    a, b = (R.raster(P, C, Rk, box, px, (g,) * 3) for g in (0, 255)); return np.dstack([a, np.where((a == b).all(2), 255, 0).astype(np.uint8)])


def scaled(im, size):
    """Resized with premultiplied colour, so that no fringe of the ground appears."""
    a = im.astype(np.float32) / 255; a[..., :3] *= a[..., 3:]; ch = [np.asarray(Image.fromarray(a[..., k]).resize(size, Image.LANCZOS)) for k in range(4)]
    al = np.clip(ch[3], 0, 1); rgb = np.stack(ch[:3], -1) / np.maximum(al, 1 / 255)[..., None]
    return Image.fromarray((np.clip(np.dstack([rgb, al]), 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")


def shade(d, N, Rk, theme):
    c = R.CMAP(np.clip(d / R.CAP, 0, 1))[:, :3]; c[np.isnan(d)] = R.NODATA; low = dict(light=0.35, dark=0.6)[theme]
    return c * (low + (1 - low) * np.abs(N @ Rk[2]))[:, None]


def save(im, path, quality=80):
    im.save(path, quality=quality, alpha_quality=80, method=6); print(path.name, im.size, path.stat().st_size // 1024, "KB")


def overview(src, assets, cells, width=1656):
    z = arrays(src / "mesh.npz"); V, N, d = z["V"].astype(np.float64), z["N"], z["d"]; Rw = R.frame(45, 35); box = R.bounds(V, Rw); px = (box[1] - box[0]) / 1800
    for theme in GROUND:
        im = layer(V, shade(d, N, Rw, theme), Rw, box, px); im = scaled(im, (width, round(width * im.shape[0] / im.shape[1]))); save(im, assets / f"mesh{SUFFIX[theme]}.webp")
        g = ImageDraw.Draw(im); k = width / (box[1] - box[0]); f = font(50); r = 40
        for i, c in cells.items():
            u, w, _ = R.project(np.array([[*c["xy"], c["top"]]]), Rw)[0]; x, y = (u - box[0]) * k, (box[3] - w) * k; y1 = max(y - 70, r + 4)
            g.line([(x, y), (x, y1)], fill=INK[theme], width=5); g.ellipse([x - 7, y - 7, x + 7, y + 7], fill=INK[theme])
            g.ellipse([x - r, y1 - r, x + r, y1 + r], fill=INK[theme], outline=GROUND[theme], width=4); g.text((x, y1), str(i), font=f, fill=GROUND[theme], anchor="mm")
        save(im, assets / f"mesh-cells{SUFFIX[theme]}.webp")


def close(src, assets, i, size=(812, 910), margin=14):
    """One cell from the nearest point of the path, 30 degrees down, 16 m across; the cell itself as a box of lines."""
    z = arrays(src / f"cell-{i}.npz"); V, N, d, lost, xy, q, X = (z[k] for k in ("V", "N", "d", "lost", "xy", "view", "X")); V = V.astype(np.float64)
    if i <= 4:
        lost = lost[:0]
    az = float(np.degrees(np.arctan2(*(xy - q)[::-1]))) if np.hypot(*(xy - q)) > 1 else 45.0; Rk = R.frame(az, 30); P = np.r_[V, lost]; box = R.bounds(P, Rk, 0.5)
    lo, hi = np.percentile(X[:, 2], [1, 99.8]); out = {}
    for theme in GROUND:
        im = layer(P, np.r_[shade(d, N, Rk, theme), np.tile([to_rgb(LOST[theme])], (len(lost), 1))], Rk, box, 0.02); there = np.argwhere(im[..., 3] > 0); (y0, x0), (y1, x1) = there.min(0), there.max(0) + 1
        k = min((size[0] - 2 * margin) / (x1 - x0), (size[1] - 2 * margin) / (y1 - y0)); part = scaled(im[y0:y1, x0:x1], (round((x1 - x0) * k), round((y1 - y0) * k)))
        o = Image.new("RGBA", size, (0, 0, 0, 0)); at = ((size[0] - part.width) // 2, size[1] - margin - part.height); o.paste(part, at)
        corner = lambda a, b, h: tuple((np.array([(R.project(np.array([[xy[0] + a, xy[1] + b, h]]), Rk)[0, 0] - box[0]) / 0.02 - x0,
                                                  (box[3] - R.project(np.array([[xy[0] + a, xy[1] + b, h]]), Rk)[0, 1]) / 0.02 - y0]) * k + at).tolist())
        g = ImageDraw.Draw(o); ring = [(-2.5, -2.5), (2.5, -2.5), (2.5, 2.5), (-2.5, 2.5)]
        for wide, col in ((6, GROUND[theme]), (3, INK[theme])):
            for h in (lo, hi):
                g.line([corner(*p, h) for p in ring + ring[:1]], fill=col, width=wide, joint="curve")
            for p in ring:
                g.line([corner(*p, lo), corner(*p, hi)], fill=col, width=wide)
        save(o, assets / f"cell-{i}{SUFFIX[theme]}.webp", 72)


def key(unit="cm to the nearest survey point", lost=False):
    """The colour scale as a drawing of the page, with letters of one size on every screen."""
    n = len(SEQ_BLUE); stops = "".join(f'<stop offset="{i / (n - 1):.1f}" stop-color="{h}"/>' for i, h in enumerate(SEQ_BLUE)); W = 330
    t = "".join(f'<line class="grid" x1="{10 + 10 * v}" x2="{10 + 10 * v}" y1="16" y2="21"/><text class="tick" x="{10 + 10 * v}" y="34" text-anchor="middle">{v}{" or more" * (v == 25)}</text>' for v in (0, 5, 10, 15, 20, 25))
    return (f'<svg class="key" style="max-width: {W}px" viewBox="0 0 {W} 54" role="img" aria-label="Colour scale: distance to the nearest survey point, from light blue at 0 cm to dark blue at 25 cm or more.">'
            f'<defs><linearGradient id="mesh-key">{stops}</linearGradient></defs><rect x="10" y="4" width="250" height="12" fill="url(#mesh-key)"/>{t}<text class="tick" x="10" y="50">{unit}</text></svg>')


def draw(src, assets):
    rec = json.loads((src / "cells.json").read_text()); assert rec["PASS"]; cells = {}
    for i in range(1, 9):
        z = arrays(src / f"cell-{i}.npz"); cells[i] = dict(xy=z["xy"], top=float(np.percentile(z["X"][:, 2], 99))); close(src, assets, i)
    overview(src, assets, cells); print(key())


def film(assets, sweeps, every=171, rate=10.0, hold=8, fps=3):
    """grow.webp as two videos: the ground replaced by the page's, the time of the walk written in, the last frame held for `hold` frames."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs/tools")); import pictures
    im = Image.open(assets / "grow.webp"); f = font(34); n = im.n_frames
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        for k in range(n):
            im.seek(k); im.convert("RGB").save(t / "f.png"); c, a = pictures.cut(t / "f.png"); s = min((k + 1) * every, sweeps) / rate
            for theme in GROUND:
                g = np.array(to_rgb(GROUND[theme])); o = Image.fromarray(((c * a[..., None] + g * (1 - a[..., None])) * 255 + 0.5).astype(np.uint8)); o = o.crop((0, 0, 960, 984))
                ImageDraw.Draw(o).text((24, 20), f"{int(s // 60)} min {int(s % 60):02d} s", font=f, fill=INK[theme])
                for j in range(hold if k == n - 1 else 1):
                    o.save(t / f"{theme}-{k + j:03d}.png")
        for theme in GROUND:
            dst = assets / f"grow{SUFFIX[theme]}.mp4"
            subprocess.run([os.environ.get("FFMPEG", "ffmpeg"), "-v", "error", "-y", "-framerate", str(fps), "-i", str(t / f"{theme}-%03d.png"), "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-preset", "slow", "-crf", "27", "-movflags", "+faststart", str(dst)], check=True)
            Image.open(t / f"{theme}-{n - 1:03d}.png").save(assets / f"grow-poster{SUFFIX[theme]}.webp", quality=75, method=6); print(dst.name, dst.stat().st_size // 1024, "KB", n + hold - 1, "frames")


if __name__ == "__main__":
    film(Path(sys.argv[1]), int(sys.argv[2]))
