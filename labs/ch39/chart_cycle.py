"""Figure 39.1: a cycle of three walks that does not close, with the gap measured in the lab's run.

    python labs/ch39/chart_cycle.py [SITE_JSON]      default results/ch39/all_clouds/full/site.json

Writes docs/assets/ch39/cycle{,-dark,-narrow,-narrow-dark}.webp and the block ch39-cycle in Chapter 39. A schematic: the frames
stand where there is room for them and the gap is drawn far larger than it is; only the two numbers are measured.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "docs/tools")]
import figures                                                                # noqa: E402
from labs.ch01.chart import put                                               # noqa: E402
from recon3d.docpages import ChapterDoc                                       # noqa: E402

ALT = ("Three coordinate frames at the corners of a triangle, walks 03, 04 and 05. Arrows lead from 03 to 04, from 04 to 05 and back to 03. "
       "The frame that comes back, dashed, stands beside the first one and is slightly turned. The gap between them is marked {gap}.")


def draw(t_m, r_deg):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(6.2, 3.5)); ax.set_aspect("equal"); ax.axis("off")
    ink, blue, orange = "#161616", "#1f6fc9", "#d1551a"

    def frame(x, y, turn, c, ls="-"):
        for a in (turn, turn + 90):
            d = np.cos(np.radians(a)), np.sin(np.radians(a))
            ax.annotate("", (x + d[0], y + d[1]), (x, y), arrowprops=dict(arrowstyle="-|>", lw=2, color=c, ls=ls, shrinkA=0, shrinkB=0))
        ax.plot(x, y, "o", ms=5, color=c)

    def way(a, b, bend, c=ink):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", lw=1.3, color=c, connectionstyle=f"arc3,rad={bend}"))

    frame(0, 0, 0, blue); frame(3.6, 3.2, 25, blue); frame(7.4, .3, -15, blue); frame(1.45, -.95, 12, orange, "--")
    way((.5, 1.25), (3.2, 3.2), -.2); way((4.9, 3.3), (7.5, 1.75), -.2); way((7.1, .1), (2.75, -.8), -.15)
    ax.plot([0, 1.45], [0, -.95], color=orange, lw=1.2, ls=":")
    ax.text(-.4, .45, "walk 03", ha="right", color=blue); ax.text(3.75, 4.55, "walk 04", ha="left", color=blue); ax.text(8.5, .35, "walk 05", color=blue)
    ax.text(1.35, 2.75, "03 into 04", ha="right"); ax.text(6.75, 3.0, "04 into 05"); ax.text(5.0, -1.45, "05 back into 03", ha="center")
    ax.text(.2, -1.15, f"gap {100 * t_m:.0f} cm,\n{r_deg:.2f}°", ha="right", va="center", color=orange, weight="bold")
    ax.set_xlim(-2.4, 10.2); ax.set_ylim(-1.9, 5.0)
    return fig


if __name__ == "__main__":
    c = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results/ch39/all_clouds/full/site.json").read_text())["cycles"]["kb03-kb04-kb05"]
    html = figures.save(draw(c["t_m"], c["r_deg"]), ROOT / "docs/assets/ch39/cycle", "../assets/ch39/cycle",
                        ALT.format(gap=f"{100 * c['t_m']:.0f} cm and {c['r_deg']:.2f} degrees"))
    doc = ChapterDoc("39-mapping-a-whole-site"); doc.write_text(put(doc.read_text(), "ch39-cycle", html.rstrip()))
