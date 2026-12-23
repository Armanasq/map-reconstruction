"""Figure 17.2: a beam that ends in a wall, seen steeply and at a grazing angle, in cells of 10 cm.

    python labs/ch17/chart_grazing.py            writes docs/assets/ch17/grazing.webp and its dark and phone versions

A schematic with a plane wall 3 cm deep in its row of cells. The cells a beam crosses are found by exact intersection.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs/tools"))
import figures  # noqa: E402

BLUE, ORANGE = "#1f6fc9", "#d1551a"
ALT = ("Two plans of a wall in a row of square cells. A beam at 30 degrees from the normal enters the row and ends in the "
       "same cell. A beam at 78 degrees enters the row three cells before its end and crosses those three cells, which "
       "also hold the wall.")
V, DEPTH, END = 1.0, 0.7, 6.60                # cell side, depth of the wall in its row, place where the beam ends


def crossed(a, b):
    """Cells of side V that the segment a -> b enters, in order, the last one holding b."""
    d = b - a; t = [0.0, 1.0]
    for k in range(2):
        lines = np.arange(np.ceil(min(a[k], b[k])), np.floor(max(a[k], b[k])) + 1)
        t += [(q - a[k]) / d[k] for q in lines] if d[k] else []
    t = np.unique(np.clip(t, 0, 1)); mid = (t[:-1] + t[1:]) / 2
    return [tuple(c) for c in np.floor(a + mid[:, None] * d).astype(int)]


def main():
    plt.rcParams.update({"font.size": 9, "axes.titlelocation": "left", "axes.titlesize": 10})
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.75))
    for ax, angle in zip(axs, (30, 78)):
        end = np.array([END, -DEPTH]); s = np.sin(np.radians(angle)); c = np.cos(np.radians(angle))
        far = min(1.68 / c, 6.2 / s); start = end - far * np.array([s, -c])
        cells = crossed(start, end)
        for x, y in cells[:-1]:
            wall = y == -1
            ax.add_patch(plt.Rectangle((x, y), 1, 1, fc=BLUE, alpha=.55 if wall else .14, lw=0))
        ax.add_patch(plt.Rectangle(cells[-1], 1, 1, fc=ORANGE, alpha=.6, lw=0))
        for x in range(9):
            ax.plot([x, x], [-1, 1], c="#8a867e", lw=.6)
        for y in (-1, 0, 1):
            ax.plot([0, 8], [y, y], c="#8a867e", lw=.6)
        ax.plot([0, 8], [-DEPTH, -DEPTH], c="#161616", lw=2.5)
        ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.8, shrinkA=0, shrinkB=0, mutation_scale=13))
        n = sum(y == -1 for _, y in cells[:-1])
        ax.set_title(f"{angle}° from the normal: {n} of the wall's cells crossed")
        ax.text(0, -1.12, "wall", va="top"); ax.text(cells[-1][0] + .5, -1.12, "hit", va="top", ha="center", color=ORANGE)
        if n:
            ax.text(cells[-1][0] - n / 2, -1.12, "crossed: free", va="top", ha="center", color=BLUE)
        ax.set(xlim=(-.05, 8.05), ylim=(-1.6, 1.12), aspect="equal"); ax.axis("off")
        print(angle, cells)
    print(figures.save(fig, ROOT / "docs/assets/ch17/grazing", "../assets/ch17/grazing", ALT))


if __name__ == "__main__":
    main()
