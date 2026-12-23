"""Section 10.8: the paths of the development and of the held-out sequences, all to one scale.

    SPIRES_ROOT=<dataset root> python -m labs.ch10.chart_split
"""
import numpy as np
from recon3d import spires as S
from labs.plate import BLUE, GREEN, INK, ORANGE, VIOLET, plate, plt

ROOT = S.ROOT / "sequences"
SITES = (("Keble College 02 to 05\ndevelopment", (("2024-03-12-keble-college-02", "02", ORANGE, "--"), ("2024-03-12-keble-college-03", "03", VIOLET, "-."),
                                        ("2024-03-12-keble-college-05", "05", GREEN, ":"), ("2024-03-12-keble-college-04", "04", BLUE, "-"))),
         ("Christ Church 02\nheld out", (("2024-03-18-christ-church-02", "02", INK, "-"),)), ("Observatory Quarter 01\nheld out", (("2024-03-13-observatory-quarter-01", "01", INK, "-"),)))
paths = [[(k, c, l, S.tum(ROOT / s / "processed/trajectory/gt-tum.txt")[1][::10, :2, 3]) for s, k, c, l in seqs] for _, seqs in SITES]
boxes = [(np.min([p.min(0) for *_, p in q], 0), np.max([p.max(0) for *_, p in q], 0)) for q in paths]
half = max((hi - lo).max() for lo, hi in boxes) / 2 + 8
fig, axs = plt.subplots(1, 3, figsize=(8.6, 3.6))
for ax, (title, _), q, (lo, hi) in zip(axs, SITES, paths, boxes):
    c = (lo + hi) / 2
    for k, col, ls, p in q:
        ax.plot(*(p - c).T, color=col, ls=ls, lw=5 if k == "04" else 1.5, alpha=.45 if k == "04" else 1, zorder=1 if k == "04" else 2, label=k)
        print(title.split("\n")[0], k, f"{np.linalg.norm(np.diff(p, axis=0), axis=1).sum():.0f} m")
    ax.set(xlim=(-half, half), ylim=(-half, half), title=title); ax.set_aspect("equal"); ax.axis("off")
    if len(q) > 1:
        h, l = ax.get_legend_handles_labels(); o = np.argsort(l); ax.legend([h[i] for i in o], [l[i] for i in o], loc="lower center", ncols=4, handlelength=1.8, columnspacing=1, bbox_to_anchor=(.5, -.12))
    ax.plot([-half, -half + 50], [half - 6] * 2, color=INK, lw=1.5); ax.text(-half + 25, half - 10, "50 m", ha="center", va="top")
plate(fig, "10-the-oxford-spires-dataset", "split",
      "Walked paths from above, to one scale. The four Keble College paths overlap in the same two quadrangles. Christ Church 02 and Observatory Quarter 01 are single paths at two other sites.")
