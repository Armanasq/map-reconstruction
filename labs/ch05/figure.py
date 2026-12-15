"""Chapter 5 Figure 5.1: the survey labelled by structure, the façade of Figure 1.2 in elevation and the site from above.

    python -m labs.ch05.figure CLASSIFY_RUN OUT.webp

CLASSIFY_RUN is full/ of labs.ch05.classify (figure.npz). Colours: planar in neutral grey, the three smaller classes in
the course's validated categorical slots 1-3 (edge blue, thin orange, vegetated aqua), drawn on top of planar.
"""
import io, sys
from pathlib import Path
import numpy as np

COL = {1: "#b5b0a6", 2: "#257de0", 4: "#00b894", 3: "#f47230"}               # drawing order: planar, edge, vegetated, thin


def main(run, dst):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from PIL import Image
    d = np.load(Path(run) / "figure.npz"); fa, top = d["facade"], d["top"]
    fig = plt.figure(figsize=(13, 6.6), dpi=140)
    a1 = fig.add_axes([0.0, 0.08, 0.56, 0.86]); a2 = fig.add_axes([0.58, 0.08, 0.42, 0.86])
    for c, col in COL.items():
        m = fa[:, 3] == c; a1.scatter(fa[m, 0], fa[m, 2], s=0.25 if c != 3 else 1.2, c=col, linewidths=0, rasterized=True)
        m = top[:, 3] == c; a2.scatter(top[m, 0], top[m, 1], s=0.05 if c != 3 else 0.6, c=col, linewidths=0, rasterized=True)
    for a, t in ((a1, "façade of Figure 1.2, elevation"), (a2, "the survey around the sequence, from above")):
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.set_title(t, color="#7a766e", fontsize=12)
        for sp in a.spines.values(): sp.set_visible(False)
    names = {1: "planar", 2: "edge", 3: "thin", 4: "vegetated"}
    fig.legend([Line2D([], [], ls="", marker="s", ms=9, color=COL[c]) for c in (1, 2, 3, 4)], [names[c] for c in (1, 2, 3, 4)],
               loc="lower center", ncol=4, frameon=False, labelcolor="#7a766e", fontsize=12)
    buf = io.BytesIO(); fig.savefig(buf, format="png", transparent=True, bbox_inches="tight"); plt.close(fig)
    Image.open(buf).save(dst, "WEBP", quality=88, method=6); print("wrote", dst, Path(dst).stat().st_size)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
