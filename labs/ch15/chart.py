"""Figure 15.6 and the Chapter 15 tables.

    python labs/ch15/chart.py RUNS_DIR

RUNS_DIR holds ch15/accumulate/full/{accumulate.json, map_far.npz}. Writes docs/assets/ch15/far.webp, far-dark.webp and their phone versions far-narrow (map points more
than 20 cm from the survey, seen from above, in 0.5 m cells, split by how many sweeps put a return in their 10 cm voxel;
the course's sequential blue ramp, darker for more points; the walked path in orange) and fills the tables of
docs/15-accumulating-a-point-cloud-map/. Needs SPIRES_ROOT for the trajectory.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put, themed                           # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("15-accumulating-a-point-cloud-map")


def figure(p, nsw, path, dst):
    """The two maps beside each other, and one above the other (-narrow) for a phone, in light and in dark ink."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    lo = np.floor(np.r_[p[:, :2].min(0), path[:, :2].min(0)].reshape(2, 2).min(0)) - 2
    hi = np.ceil(np.r_[p[:, :2].max(0), path[:, :2].max(0)].reshape(2, 2).max(0)) + 2
    bx, by = np.arange(lo[0], hi[0] + 0.5, 0.5), np.arange(lo[1], hi[1] + 0.5, 0.5)
    edges = [1, 3, 10, 30, 100, 300, 1e9]
    for T, out, rc in themed(dst):
        rc = {**rc, "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none", "font.size": 9}
        for phone in (False, True):
            with plt.rc_context(rc):
                cmap = ListedColormap(T["seq"]).with_extremes(under="none"); norm = BoundaryNorm(edges, cmap.N)
                fig, axes = plt.subplots(*((2, 1) if phone else (1, 2)), figsize=(3.69, 6.9) if phone else (8.6, 3.9), dpi=192,
                                         sharey=True, sharex=True, layout="constrained")
                for ax, sel, title in ((axes[0], nsw > 10, "seen by more than 10 sweeps"), (axes[1], nsw <= 10, "seen by 10 sweeps or fewer")):
                    H = np.histogram2d(p[sel, 0], p[sel, 1], bins=[bx, by])[0]
                    im = ax.imshow(H.T, origin="lower", extent=[bx[0], bx[-1], by[0], by[-1]], cmap=cmap, norm=norm, interpolation="nearest")
                    ax.plot(path[:, 0], path[:, 1], color=T["s2"], lw=0.8)
                    ax.set_title(f"{title}:\n{sel.mean():.0%} of far points", fontsize=9.5); ax.set_aspect("equal")
                    for s in ax.spines.values():
                        s.set_visible(False)
                for ax in ([axes[1]] if phone else axes):
                    ax.set_xlabel("x (m)")
                for ax in (axes if phone else [axes[0]]):
                    ax.set_ylabel("y (m)")
                cb = fig.colorbar(im, ax=axes, ticks=edges[:-1], **(dict(location="bottom", fraction=0.03, pad=0.01) if phone else dict(fraction=0.03, pad=0.01)))
                cb.set_label("far points per 0.5 m cell"); cb.outline.set_visible(False)
                name = out.with_name(out.name.replace("far", "far-narrow")) if phone else out
                fig.savefig(name, format="webp", pil_kwargs=dict(quality=85)); plt.close(fig)


def scores(d):
    m, s = d["map"], d["SOR"]
    rows = [("accumulated, 1 cm voxels", f"{m['points']:,}", m["precision"], m["recall"], m["median_m"] * 1000),
            ("after outlier removal", f"{m['points'] - s['removed']:,}", s["precision"], s["recall"], None)]
    out = "| Map | points | precision at 5 cm | recall at 5 cm | median distance to the survey |\n|---|---:|---:|---:|---:|\n"
    return out + "\n".join(f"| {a} | {b} | {c:.3f} | {e:.3f} | {'not computed' if f is None else f'{f:.1f} mm'} |" for a, b, c, e, f in rows)


def thresholds(d):
    m = d["map"]; ts = ("0.03", "0.05", "0.1", "0.2")
    return ("| Threshold | " + " | ".join(f"{float(t) * 100:.0f} cm" for t in ts) + " |\n|---|" + "---:|" * len(ts) + "\n"
            + "| precision | " + " | ".join(f"{m['precision_by_threshold'][t]:.3f}" for t in ts) + " |\n"
            + "| recall | " + " | ".join(f"{m['recall_by_threshold'][t]:.3f}" for t in ts) + " |")


def groups(d):
    out = "| Group | far points | extent x × y × z (m) | height from the sensor path (m) |\n|---:|---:|---|---|\n"
    for g in d["far"]["groups_top"][:5]:
        e = g["extent_m"]; h = g["height_above_ground_m"]
        out += f"| {g['rank']} | {g['points']:,} | {e[0]:.0f} × {e[1]:.0f} × {e[2]:.0f} | {h[0]:+.1f} to {h[1]:+.1f} |\n"
    return out.rstrip("\n")


if __name__ == "__main__":
    from recon3d import spires as S
    r = Path(sys.argv[1]) / "ch15/accumulate/full"; d = json.loads((r / "accumulate.json").read_text()); z = np.load(r / "map_far.npz")
    TS, TT = S.tum(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    path = S.interp(TS, TT, np.arange(TS[0], TS[-1], 0.5))[:, :3, 3]; path = path[np.isfinite(path[:, 0])]
    (ROOT / "docs/assets/ch15").mkdir(parents=True, exist_ok=True); figure(z["p"], z["nsw"], path, ROOT / "docs/assets/ch15/far.webp")
    doc = DOC.read_text()
    for name, f in (("scores-table", scores), ("threshold-table", thresholds), ("groups-table", groups)):
        doc = put(doc, name, f(d))
    DOC.write_text(doc); print("updated", DOC)
