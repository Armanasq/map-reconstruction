"""Figure of the Chapter 22 lab page: how far apart the two echoes of one firing are, over every sweep of the walk.

    python labs/ch22/chart.py FIRING_MODEL.json STEM         # STEM.webp, -dark, -narrow, -narrow-dark; prints the HTML

FIRING_MODEL.json is the record of labs.ch22.firing_model (results/ch22/firing/full/firing_model.json). The outline is the count
of firings with two echoes per 1 cm of separation, on a log scale; an empty bin lies on the bottom of the plot."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs/tools"))
import figures                                                               # noqa: E402

ALT = ("Histogram of the separation between the two echoes of a firing over all sweeps, log scale. Below 0.3 m each bin of 1 cm holds at most four "
       "firings. From 0.3 m the count rises steeply to about 22,000 near 1.2 m, and then falls slowly to about 13,000 at 3 m.")
FLOOR = 0.5


def figure(plt, hist):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#d9d9d6"})
    fig, ax = plt.subplots(figsize=(8.6, 3.6)); edges, n = np.array(hist["edges_m"]), np.array(hist["counts"], float)
    assert len(edges) == len(n) + 1
    ax.stairs(np.maximum(n, FLOOR), edges, baseline=FLOOR, fill=True, color="#1f6fc9", lw=0)
    ax.set_yscale("log"); ax.set_xlim(0, 3); ax.set_ylim(FLOOR, 1e5)
    ax.set_xlabel("distance between the two echoes (m)"); ax.set_ylabel("firings per 1 cm")
    return fig


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    stem = Path(sys.argv[2])
    print(figures.save(figure(plt, json.loads(Path(sys.argv[1]).read_text())["measured"]["separation_hist"]), stem, "../assets/ch22/" + stem.name, ALT))
