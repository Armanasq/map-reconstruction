"""Figure of Section 20.4: two walls that face each other, under a shift of the map and under readings that are too short.

    python labs/ch20/chart_walls.py              writes docs/assets/ch20/walls.webp and its dark and phone versions

A schematic: the displacement is drawn far larger than its 2 cm.
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs/tools"))
import figures  # noqa: E402

BLUE, ORANGE = "#1f6fc9", "#d1551a"
ALT = ("Two plans of a sensor between two walls, the left one facing east and the right one facing west. Left panel, the map is shifted "
       "to the east: the mapped left wall lies in front of the surveyed one, the mapped right wall behind it. Right panel, the readings are too "
       "short: both mapped walls lie in front, nearer to the sensor.")


def main():
    plt.rcParams.update({"font.size": 9, "axes.titlelocation": "left", "axes.titlesize": 10})
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.8))
    for ax, title, moves in ((axs[0], "Map shifted to the east", (1, 1)), (axs[1], "Readings too short", (1, -1))):
        for x, move, name in ((0, moves[0], "faces east"), (8, moves[1], "faces west")):
            front = move * (1 if x == 0 else -1) > 0; c = ORANGE if front else BLUE
            ax.plot([x, x], [0, 3.2], c="#161616", lw=3, solid_capstyle="butt")
            ax.plot([x + move] * 2, [0, 3.2], c=c, lw=3, ls=(0, (2.2, 1.2)))
            for y in (.6, 1.6, 2.6):
                ax.annotate("", (x + move, y), (x, y), arrowprops=dict(arrowstyle="-|>", color="#8a867e", lw=1, shrinkA=2, shrinkB=2))
            ax.text(x, 3.4, name, ha="left" if x == 0 else "right", va="bottom")
            ax.text(max(x, x + move) if x else x, -.2, "+ in front" if front else "\u2212 behind", color=c, ha="left" if x == 0 else "right", va="top")
        ax.plot(4, 1.6, "o", c="#161616", ms=8); ax.text(4, 1.1, "sensor", ha="center", va="top")
        ax.set_title(title); ax.set(xlim=(-1, 10), ylim=(-.9, 4.0), aspect="equal", xticks=[], yticks=[])
        for side in ax.spines.values():                                     # a frame keeps the two plans apart
            side.set(visible=True, color="#d9d9d6")
    keys = [plt.Line2D([], [], c="#161616", lw=3, label="survey"), plt.Line2D([], [], c="#8a867e", lw=3, ls=(0, (2.2, 1.2)), label="map")]
    fig.legend(handles=keys, loc="outside lower center", ncols=2, frameon=False)
    print(figures.save(fig, ROOT / "docs/assets/ch20/walls", "../assets/ch20/walls", ALT))


if __name__ == "__main__":
    main()
