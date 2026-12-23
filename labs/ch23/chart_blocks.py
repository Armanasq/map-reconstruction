"""The figure of Section 23.4: one step length for all elements against one decision per element.

    python labs/ch23/chart_blocks.py       # writes docs/assets/ch23/blocks{,-dark,-narrow,-narrow-dark}.webp, prints the HTML

The two elements and their numbers are the example of the page, not a measurement."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs/tools"))
import figures                                                               # noqa: E402

STEP = (10, -12)                                                             # change of each element's part of the bound
KEPT, BACK = "#1f6fc9", "#d1551a"
ALT = ("Two bar charts of the change of the bound. With one decision for both elements the plus 10 of element 1 and the minus 12 of element 2 add "
       "up to minus 2, and all bars are hollow: the whole step is taken back. With one decision each, the bar of element 1 is filled, the one of "
       "element 2 is hollow, and the bound gains 10.")


def main():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.titlelocation": "left", "axes.titlesize": 10})
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.5), sharey=True)
    for ax, title, keep in ((axs[0], "One decision for both", [sum(STEP) >= 0] * 2), (axs[1], "One decision each", [s >= 0 for s in STEP])):
        total = sum(s for s, k in zip(STEP, keep) if k) if any(keep) else sum(STEP)
        for y, (v, k) in enumerate((*zip(STEP, keep), (total, any(keep)))):
            ax.barh(y, v, height=.52, color=KEPT if k else "none", edgecolor=KEPT if k else BACK, lw=1.4, ls="-" if k else "--")
            ax.text(v + (.7 if v > 0 else -.7), y, f"{v:+d}".replace("-", "\u2212"), va="center", ha="left" if v > 0 else "right")
        ax.axvline(0, color="#161616", lw=1); ax.axhline(1.5, color="#d9d9d6", lw=1)
        ax.set_xlim(-16, 14); ax.set_ylim(2.5, -.5); ax.set_title(title); ax.set_xlabel("change of the bound")
        ax.set_yticks(range(3), ["element 1", "element 2", "together"]); ax.tick_params(axis="y", length=0)
    axs[0].legend(handles=[Patch(fc=KEPT, ec=KEPT, label="kept"), Patch(fc="none", ec=BACK, ls="--", lw=1.4, label="taken back")],
                  loc="lower right", frameon=False)
    print(figures.save(fig, ROOT / "docs/assets/ch23/blocks", "../assets/ch23/blocks", ALT))


if __name__ == "__main__":
    main()
