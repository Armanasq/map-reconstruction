"""A ray inside the layer of voxels that holds a horizontal plane (engineering page of Chapter 17).

    python labs/ch17/chart_layer.py              writes docs/assets/ch17/layer.webp and its dark and phone versions

A schematic, to scale for voxels of 10 cm, a plane 3.7 cm above the floor of its layer and a ray at 75 degrees.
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
V, H0, ANGLE, END = 10.0, 3.7, 75, 44.0       # cm, cm, degrees from the normal, cm
ALT = ("Side view of one layer of voxels, 10 cm high, with a plane 3.7 cm above its floor. A ray at 75 degrees from the vertical "
       "comes from above, enters the layer at its ceiling and ends on the plane 23.5 cm further on. The two voxels it crossed before the "
       "last one are marked free. The height from the plane to the ceiling is labelled v minus h0, the height below the plane h0.")


def main():
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(7.4, 3.1)); tan = np.tan(np.radians(ANGLE)); enter = END - (V - H0) * tan
    first, last = int(enter // V), int(END // V)
    for i in range(first, last):
        ax.add_patch(plt.Rectangle((i * V, 0), V, V, fc=BLUE, alpha=.45, lw=0))
    ax.add_patch(plt.Rectangle((last * V, 0), V, V, fc=ORANGE, alpha=.6, lw=0))
    for x in range(0, 61, 10):
        ax.plot([x, x], [0, V], c="#8a867e", lw=.7)
    for y in (0, V):
        ax.plot([0, 60], [y, y], c="#8a867e", lw=.7)
    ax.plot([0, 60], [H0, H0], c="#161616", lw=2.5)
    top = 15.5; ax.plot([END - (top - H0) * tan, enter], [top, V], c=BLUE, lw=1.8, ls=(0, (4, 3)))
    ax.annotate("", (END, H0), (enter, V), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2, shrinkA=0, shrinkB=0, mutation_scale=14))
    two = dict(arrowstyle="<->", color="#161616", lw=1, shrinkA=0, shrinkB=0)
    for lo, hi, name in ((H0, V, "$v - h_0$"), (0, H0, "$h_0$")):
        ax.annotate("", (62, lo), (62, hi), arrowprops=two); ax.text(63, (lo + hi) / 2, name, va="center")
    ax.annotate("", (enter, 11.3), (END, 11.3), arrowprops=two)
    ax.text((enter + END) / 2, 12, r"$(v - h_0)\,\tan\theta$", ha="center", va="bottom")
    ax.text(0, -1, "plane", va="top"); ax.text((first + last) / 2 * V, -1, "crossed: free", va="top", ha="center", color=BLUE)
    ax.text((last + .5) * V, -1, "hit", va="top", ha="center", color=ORANGE)
    ax.set(xlim=(-1, 71), ylim=(-4, 16), aspect="equal"); ax.axis("off")
    print(first, last, enter)
    print(figures.save(fig, ROOT / "docs/assets/ch17/layer", "../assets/ch17/layer", ALT))


if __name__ == "__main__":
    main()
