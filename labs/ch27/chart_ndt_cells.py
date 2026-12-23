"""The figure of Section 27.4: a wall of the synthetic room on a cell face, and the same room moved off the faces.

    python labs/ch27/chart_ndt_cells.py    # writes docs/assets/ch27/ndt-cells{,-dark,-narrow,-narrow-dark}.webp, prints the HTML

Room, move and NDT are those of tests/test_ch27.py. Before drawing, NDT is run on both rooms and the shares of points in cells
that hold a Gaussian are printed, because the page and the panel titles quote them."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "docs/tools"))
import figures                                                               # noqa: E402
from labs.ch27 import register as R                                          # noqa: E402
from tests.test_ch27 import moved, room                                      # noqa: E402

SCORES, NOTHING = "#1f6fc9", "#d1551a"
ALT = ("Two top views of three metres of a wall over a grid of 1 m cells. In the first the wall runs along a cell face, the cells on its right are "
       "shaded, and the moved wall lies in the unshaded cells on its left, drawn as orange crosses. In the second the wall runs through the shaded "
       "cells, and the moved wall lies in the same cells, drawn as blue dots.")


def main():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlelocation": "left", "axes.titlesize": 10})
    T = moved(); fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.4))
    for ax, shift, where in zip(axs, ([0, 0, 0], [.37, .21, .43]), ("on a cell face", "inside the cells")):
        p = room() + np.array(shift); src = (p - T[:3, 3]) @ T[:3, :3]; ndt = R.NDT(p); q = p - shift
        hit = np.array([tuple(k) in ndt.idx for k in np.floor(src).astype(int)])
        t, r = R.err(T, ndt.align(src, np.eye(4)))
        planes = {"floor": q[:, 2] == -1, "x = -5": q[:, 0] == -5, "y = -4": q[:, 1] == -4, "y = 4": q[:, 1] == 4}
        print(f"wall {where}: {hit.mean():.0%} of the points in a cell with a Gaussian,",
              ", ".join(f"{n} {hit[m].mean():.0%}" for n, m in planes.items()), f"; NDT ends {t * 1000:.1f} mm, {r:.3f} deg off", file=sys.stderr)
        wall = planes["x = -5"] & (np.floor(p[:, 2]) == 0); m = np.nonzero(wall)[0][::3]     # one layer of cells of the wall x = -5
        x0 = np.floor(p[wall, 0].min())
        for i in range(-2, 2):
            for j in range(-1, 2):
                if (int(x0) + i, j, 0) in ndt.idx:
                    ax.add_patch(plt.Rectangle((x0 + i, j), 1, 1, fc="#1f6fc9", alpha=.13, lw=0))
        for v in range(-1, 3):
            ax.axhline(v, color="#9d9a94", lw=.8, zorder=1); ax.axvline(x0 + v, color="#9d9a94", lw=.8, zorder=1)
        ax.plot(p[m, 0], p[m, 1], ".", ms=3, color="#161616", label="wall in the target")
        a, b = m[hit[m]], m[~hit[m]]
        ax.plot(src[a, 0], src[a, 1], "o", ms=3.5, color=SCORES, label="moved wall, scores")
        ax.plot(src[b, 0], src[b, 1], "x", ms=4, color=NOTHING, label="moved wall, scores nothing")
        ax.set(xlim=(x0 - 1, x0 + 2), ylim=(-1, 2), aspect="equal", xlabel="x (m)", title=f"Wall {where}")
        ax.set_xticks(x0 + np.arange(-1, 3)); ax.set_yticks(range(-1, 3)); ax.set_ylabel("y (m)")
    h, l = [], []
    for ax in axs:
        for a, b in zip(*ax.get_legend_handles_labels()):
            if b not in l and len(a.get_xdata()):
                h.append(a); l.append(b)
    axs[0].legend(h, l, loc="lower right", framealpha=1, markerscale=1.4)
    print(figures.save(fig, ROOT / "docs/assets/ch27/ndt-cells", "../assets/ch27/ndt-cells", ALT))


if __name__ == "__main__":
    main()
