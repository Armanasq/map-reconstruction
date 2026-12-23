"""Chapter 4, figure of the lab page: top-down maps of the six frame variants, coloured by distance to the survey.

    python -m labs.ch04.figure EXTRINSIC_RUN

EXTRINSIC_RUN is full/ of labs.ch04.extrinsic (maps.npz, extrinsic.json). Writes docs/assets/ch04/frames*.webp, for laptop and phone, light and
dark, and the block `frames` of the chapter's first page and of the lab page. Colours: the course's sequential blue ramp
from 0 to 20 cm (darkest beyond), orange where no survey point lies within 2 m; the survey in pale grey underneath.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "docs/tools")]
import figures  # noqa: E402
from labs.ch01.chart import put  # noqa: E402

PAGES = [ROOT / "docs/04-rotations-and-frames" / f for f in ("index.qmd", "lab-wrong-frames-in-a-real-map.qmd")]
ALT = ("Six top-down maps of the same 20 sweeps over the survey of Keble College. The correct map is light blue along every wall. The maps with the extrinsic "
       "rotation left out, the quaternion read scalar-first, and the trajectory quaternions misread are covered in orange where no surface exists, with dark blue "
       "rosettes around each sensor position. The map with the inverted extrinsic has the right walls but dark ground.")
SEQ_BLUE = ["#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
sh = lambda x: f"{x * 100:.1f}" if x < 0.01 else f"{x * 100:.0f}"
NAMES = {"V0": "correct", "V1": "rotation left out", "V2": "extrinsic read w, x, y, z",
         "V3": "extrinsic inverted", "V4": "trajectory read w, x, y, z", "V5": "trajectory read as JPL"}


def main(run):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    run = Path(run); m = np.load(run / "maps.npz"); res = json.loads((run / "extrinsic.json").read_text())["variants"]
    v0 = m["V0"]; lo, hi = np.percentile(v0[:, :2], 0.5, 0) - 8, np.percentile(v0[:, :2], 99.5, 0) + 8
    cmap = ListedColormap(SEQ_BLUE + ["#f47230"]); norm = BoundaryNorm(list(np.linspace(0, 0.2, 11)) + [2.0, 10.0], cmap.N)
    sv = m["survey"]; sv = sv[np.all((sv[:, :2] >= lo) & (sv[:, :2] <= hi), 1)]
    fig, ax = plt.subplots(2, 3, figsize=(8.6, 6.4)); W = 560; size = (hi - lo) / (hi[0] - lo[0]) * W; H = int(np.ceil(size[1]))
    cell = lambda q: tuple(np.clip(((q[:, :2] - lo) / (hi[0] - lo[0]) * W).astype(int), 0, (W - 1, H - 1)).T[::-1])
    for a, k in zip(ax.ravel(), NAMES):                                                      # one picture per panel: millions of dots are too slow to lay out
        p = m[k]; p = p[np.all((p[:, :2] >= lo) & (p[:, :2] <= hi), 1)]; d = np.where(p[:, 3] >= 8.9, 9.0, np.minimum(p[:, 3], 1.99))
        o = np.argsort(-d, kind="stable"); pic = np.zeros((H, W, 4)); pic[cell(sv)] = (.6, .58, .55, .5)   # a grey that shows on white and on black
        pic[cell(p[o])] = cmap(norm(d[o]))                                                   # the nearest return of a cell is painted last
        a.imshow(pic, origin="lower", extent=(lo[0], hi[0], lo[1], lo[1] + H / W * (hi[0] - lo[0])), interpolation="antialiased")
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_color("#7a766e")
        r = res[k]; med = r["median_all_m"]
        mt = f"median {med * 100:.1f} cm" if med is not None and med < 0.2 else (f"median {med:.2f} m" if med is not None else "median beyond 2 m")
        a.set_title(f"{k}: {NAMES[k]}\n{mt}\n{sh(r['share_beyond_2m'])} % beyond 2 m", fontsize=8.6, linespacing=1.3)
    html = figures.save(fig, ROOT / "docs/assets/ch04/frames", "../assets/ch04/frames", ALT).rstrip(); plt.close(fig)
    for f in PAGES:
        f.write_text(put(f.read_text(), "frames", html)); print("updated", f.name)


if __name__ == "__main__":
    main(sys.argv[1])
