"""Figure 39.4: where the survey is that the merged map of four walks did not reach, and how far each point lies from the frontier.

    python -m labs.ch39.chart_frontier RUN_DIR PLACEMENT_DIR PLAN.npz      from the runs of site (--all-clouds) and placement
    python -m labs.ch39.chart_frontier --figure PLAN.npz                   only the drawing, docs/assets/ch39/missed*.webp, and the page

Drawn are the survey points without a voxel of the merged map within 30 cm. The figure first showed all points without one
within 10 cm; 38 % of those have a voxel within 30 cm, so they may be mapped and only displaced (placement.py). The number of points
and their share within 5 m of a frontier cell must be those of placement.json. The survey is read to evaluate only.
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BINS = ((0, 5, "#257de0", "within 5 m"), (5, 15, "#f47230", "5 to 15 m"), (15, 1e9, "#6a4ce2", "beyond 15 m"))
XL, YL = (-140, 95), (-65, 125)
ALT = ("Plan of the college with the merged map in grey. The surface it did not reach forms bands over the buildings around the two quadrangles, "
       "with a few blocks outside. Most of the bands are orange and some violet. Blue parts, within 5 m of a black frontier cell, lie on the outer edges.")


def plan(run, placement, out):
    from scipy.spatial import cKDTree
    from labs.ch39 import site as C
    want = json.loads((placement / "placement.json").read_text())["missed"]["no_voxel_within_30cm"]; fr = np.load(run / "frontier.npy")
    z = np.load(placement / "missed.npz"); M = z["points"][z["to_voxel"] >= .3]; d = cKDTree(fr[:, :2]).query(M[:, :2])[0]
    print("points", len(M), "of", want["points"], "; within 5 m", (d <= 5).mean(), "of", want["within_5m_of_frontier"])
    if len(M) != want["points"] or abs((d <= 5).mean() - want["within_5m_of_frontier"]) > 1e-4:                # the points are stored in 32 bits
        raise SystemExit("not the points of the run")
    grey = [np.unique(np.floor(C.centres(np.load(f))[:, :2] / .5).astype(int), axis=0) for f in (run / "tiles").glob("*.npy")]
    np.savez_compressed(out, missed=M, d=d.astype(np.float32), frontier=fr[:, :2], seen=np.unique(np.concatenate(grey), axis=0) * .5 + .25)


def draw(z):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import EllipseCollection, PolyCollection
    import figures
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    M, d, f, seen = (z[k] for k in ("missed", "d", "frontier", "seen"))
    fig, ax = plt.subplots(figsize=(8.4, 10)); ax.set_aspect("equal")                       # what stays empty is cut off
    corner = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) / 2
    squares = lambda c, side, col: ax.add_collection(PolyCollection(c[:, None] + corner * side, facecolor=col, lw=0))
    squares(seen, .5, "#d9d9d6"); ax.plot([], [], "s", ms=6, mew=0, color="#d9d9d6", label="merged map")
    for lo, hi, c, name in BINS:
        s = (d > lo) & (d <= hi) if lo else d <= hi
        q, n = np.unique(np.floor(M[s, :2]).astype(int), axis=0, return_counts=True)        # 1 m squares, dot area by points
        w = np.clip(np.sqrt(n / 60), .35, 1.8)
        ax.add_collection(EllipseCollection(w, w, 0 * w, units="xy", offsets=q + .5, offset_transform=ax.transData, facecolor=c, lw=0))
        ax.scatter([], [], s=30, lw=0, color=c, label=f"not reached, {name}: {s.mean():.0%}".replace("%", " %"))
    squares(f, 1, "#161616"); ax.plot([], [], "s", ms=4, mew=0, color="#161616", label="frontier cell")
    inside = ((M[:, 0] > XL[0]) & (M[:, 0] < XL[1]) & (M[:, 1] > YL[0]) & (M[:, 1] < YL[1])).mean(); print(f"{1 - inside:.1%} of the points outside the drawing, {(M[:, 2] > 5).mean():.0%} more than 5 m above the start of walk 04")
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(loc="upper left"); figures.on_phone(ax, key_below=True)
    return fig


if __name__ == "__main__":
    if sys.argv[1] != "--figure":
        plan(*map(Path, sys.argv[1:4]))
    sys.path.insert(0, str(ROOT / "docs/tools")); import figures
    from labs.ch01.chart import put
    from recon3d.docpages import ChapterDoc
    html = figures.save(draw(np.load(sys.argv[-1])), ROOT / "docs/assets/ch39/missed", "../assets/ch39/missed", ALT)
    doc = ChapterDoc("39-mapping-a-whole-site"); doc.write_text(put(doc.read_text(), "ch39-missed", html.rstrip()))
