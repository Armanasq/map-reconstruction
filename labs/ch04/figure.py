"""Chapter 4 Figure 4.2: top-down maps of the six frame variants, coloured by distance to the survey.

    python -m labs.ch04.figure EXTRINSIC_RUN OUT.webp

EXTRINSIC_RUN is full/ of labs.ch04.extrinsic (maps.npz, extrinsic.json). Colours: the course's sequential blue ramp
from 0 to 20 cm (darkest beyond), orange where no survey point lies within 2 m; the survey in pale grey underneath.
"""
import io, json, sys
from pathlib import Path
import numpy as np

SEQ_BLUE = ["#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
sh = lambda x: f"{x * 100:.1f}" if x < 0.01 else f"{x * 100:.0f}"
NAMES = {"V0": "correct", "V1": "extrinsic rotation left out", "V2": "extrinsic quaternion read w, x, y, z",
         "V3": "extrinsic inverted", "V4": "trajectory quaternions read w, x, y, z", "V5": "trajectory quaternions as JPL"}


def main(run, dst):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from PIL import Image
    run = Path(run); m = np.load(run / "maps.npz"); res = json.loads((run / "extrinsic.json").read_text())["variants"]
    v0 = m["V0"]; lo, hi = np.percentile(v0[:, :2], 0.5, 0) - 8, np.percentile(v0[:, :2], 99.5, 0) + 8
    cmap = ListedColormap(SEQ_BLUE + ["#f47230"]); norm = BoundaryNorm(list(np.linspace(0, 0.2, 11)) + [2.0, 10.0], cmap.N)
    sv = m["survey"]; sv = sv[np.all((sv[:, :2] >= lo) & (sv[:, :2] <= hi), 1)]
    fig, ax = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=130)
    for a, k in zip(ax.ravel(), NAMES):
        p = m[k]; d = np.where(p[:, 3] >= 8.9, 9.0, np.minimum(p[:, 3], 1.99))
        o = np.argsort(-d)                                                                   # far points underneath
        a.scatter(sv[:, 0], sv[:, 1], s=0.05, c="#cfcac0", linewidths=0, rasterized=True)
        a.scatter(p[o, 0], p[o, 1], s=0.12, c=d[o], cmap=cmap, norm=norm, linewidths=0, rasterized=True)
        a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1]); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_color("#7a766e")
        r = res[k]; med = r["median_all_m"]
        mt = f"median {med * 100:.1f} cm" if med is not None and med < 0.2 else (f"median {med:.2f} m" if med is not None else "median beyond 2 m")
        a.set_title(f"{k}  {NAMES[k]}\n{mt}, {sh(r['share_beyond_2m'])} % beyond 2 m", color="#7a766e", fontsize=12, linespacing=1.4)
    fig.subplots_adjust(wspace=0.04, hspace=0.22)
    buf = io.BytesIO(); fig.savefig(buf, format="png", transparent=True, bbox_inches="tight"); plt.close(fig)
    Image.open(buf).save(dst, "WEBP", quality=88, method=6); print("wrote", dst, Path(dst).stat().st_size)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
