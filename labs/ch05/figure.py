"""Chapter 5, picture on the chapter page: the survey labelled by structure, the façade of Figure 1.2 in elevation and the site from above.

    python -m labs.ch05.figure CLASSIFY_RUN

CLASSIFY_RUN is full/ of labs.ch05.classify (figure.npz). Writes docs/assets/ch05/labels*.webp, for laptop and phone, light and dark, and the block
`labels` of the chapter's first page. Colours: planar in neutral grey, the three smaller classes in
the course's validated categorical slots 1-3 (edge blue, thin orange, vegetated aqua), drawn on top of planar.
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "docs/tools")]
import figures  # noqa: E402
from labs.ch01.chart import put  # noqa: E402

PAGE = ROOT / "docs/05-geometry-of-3d-data/index.qmd"
ALT = ("The façade of Figure 1.2 in elevation, mostly grey with blue outlines around every window, along the string courses and the doorway, and aqua shrubs at "
       "its foot. The survey from above, with grey paths and walls, blue lawns in the quadrangle and aqua hedges and trees along its edges.")
COL = {1: "#b5b0a6", 2: "#257de0", 4: "#00b894", 3: "#f47230"}               # drawing order: planar, edge, vegetated, thin


def main(run):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    d = np.load(Path(run) / "figure.npz"); fa, top = d["facade"], d["top"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 4.4), width_ratios=(1.3, 1))
    for c, col in COL.items():
        m = fa[:, 3] == c; a1.scatter(fa[m, 0], fa[m, 2], s=0.1 if c != 3 else 0.5, c=col, linewidths=0, edgecolors="none", rasterized=True)
        m = top[:, 3] == c; a2.scatter(top[m, 0], top[m, 1], s=0.02 if c != 3 else 0.25, c=col, linewidths=0, edgecolors="none", rasterized=True)
    for a, t in ((a1, "façade of Figure 1.2, elevation"), (a2, "the survey, from above")):
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=9)
        for sp in a.spines.values(): sp.set_visible(False)
    names = {1: "planar", 2: "edge", 3: "thin", 4: "vegetated"}
    a1.legend([Line2D([], [], ls="", marker="s", ms=6, color=COL[c]) for c in names], names.values(), loc="upper left", bbox_to_anchor=(0, -.02),
              ncol=4, frameon=False, fontsize=9, columnspacing=1.2, handletextpad=.3)
    html = figures.save(fig, ROOT / "docs/assets/ch05/labels", "../assets/ch05/labels", ALT).rstrip(); plt.close(fig)
    PAGE.write_text(put(PAGE.read_text(), "labels", html)); print("updated", PAGE.name)


if __name__ == "__main__":
    main(sys.argv[1])
