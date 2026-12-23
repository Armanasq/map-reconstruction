"""Figure 11.2 and the Chapter 11 tables.

    python labs/ch11/chart.py RUNS_CH11

RUNS_CH11 holds survey/full/{survey.json, occupancy.npy}. Writes docs/assets/ch11/occupancy{,-dark,-narrow,-narrow-dark}.webp (share of firing
slots without a return, by ring and 3 deg azimuth sector, over all sweeps; the course's sequential blue ramp, lighter
for fewer empty slots) and fills the tables of docs/11-reading-the-data-correctly/.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put                           # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("11-reading-the-data-correctly")


ALT = ("A heat map with azimuth from 0 to 360 degrees across and ring 0 to 63 up. Below about ring 20 nearly every slot has a return. Higher up more and more slots are "
       "empty, 60 to 100 percent at the top rings. On rings 0 to 2, between about 60 and 96 degrees of azimuth, a block is empty in nearly every sweep.")


def figure(occ):
    """The four pictures (wide and phone, light and dark) and the HTML that shows them."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from labs.ch01.chart import THEMES
    sys.path.insert(0, str(ROOT / "docs/tools")); import figures
    plt.rcParams.update({"font.size": 9}); T = THEMES["light"]; edges = [0, 0.02, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
    cmap = ListedColormap([T["low"]] + T["seq"]); fig, ax = plt.subplots(figsize=(8.6, 3.6))
    im = ax.imshow(occ, origin="lower", aspect="auto", cmap=cmap, norm=BoundaryNorm(edges, cmap.N), extent=[0, 360, -0.5, 63.5], interpolation="nearest")
    ax.set_xlabel("azimuth in the LiDAR frame (degrees)"); ax.set_ylabel("ring (0 lowest)"); ax.set_xticks(range(0, 361, 90)); ax.set_yticks([0, 16, 32, 48, 63])
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, ticks=edges); cb.set_label("share of slots empty")
    figures.on_phone(ax, ratio=0.8)
    return figures.save(fig, ROOT / "docs/assets/ch11/occupancy", "../assets/ch11/occupancy", ALT)


def states(d):
    s = d["states"]; g = s["recorded_slots"] + s["inferred_empty_slots"]
    rows = [("recorded", f"{s['recorded_slots']:,}", f"{s['recorded_slots'] / g:.2%}", "directly, as one or two returns"),
            ("recorded, no echo", "unknown", "", "not at all, without the raw packets"),
            ("inferred", f"{s['inferred_empty_slots']:,}", f"{s['inferred_empty_slots'] / g:.2%}", "from the firing grid, as a slot with no return"),
            ("missing", f"{s['missing_sweeps']} sweeps", "", "sweep spacing; a dropped return inside a sweep looks like an inferred slot"),
            ("invalid", f"{s['invalid_records']}", "", "NaN coordinates or zero range; none present")]
    return "| State | slots | share of the grid | how it is known |\n|---|---:|---:|---|\n" + "\n".join(f"| {a} | {b} | {c} | {e} |" for a, b, c, e in rows)


def near(d):
    c = np.array(d["range_below_1_5m"]["counts"]); e = np.arange(0, 1.51, 0.05); total = d["points"]
    groups = [(0, 0.10), (0.10, 0.30), (0.30, 0.60), (0.60, 1.0), (1.0, 1.5)]
    rows = []
    for a, b in groups:
        k = (e[:-1] >= a - 1e-9) & (e[1:] <= b + 1e-9); n = int(c[k].sum())
        rows.append(f"| {a:.2f}–{b:.2f} m | {n:,} | {n / total:.2%} |")
    return "| Range | returns | share of all |\n|---|---:|---:|\n" + "\n".join(rows)


if __name__ == "__main__":
    r = Path(sys.argv[1]) / "survey/full"; d = json.loads((r / "survey.json").read_text())
    (ROOT / "docs/assets/ch11").mkdir(parents=True, exist_ok=True); picture = figure(np.load(r / "occupancy.npy"))
    doc = DOC.read_text(); doc = put(doc, "states-table", states(d)); doc = put(doc, "near-table", near(d)); doc = put(doc, "occupancy", picture); DOC.write_text(doc); print("updated", DOC)
