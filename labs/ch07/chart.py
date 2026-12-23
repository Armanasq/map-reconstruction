"""Write the Chapter 7 chart and tables into docs/07-cameras/ and copy Figure 7.1.

    python labs/ch07/chart.py RUNS_CH07

RUNS_CH07 holds lines/full/lines.json and lines/full/figure.webp (left as it is when absent: results/ch07 has the numbers
only). Figure 7.7 is drawn through docs/tools/figures.py. Two series in the validated categorical slots 1-2,
labelled at their ends; the values are also in a table.
"""
import json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
sys.path.insert(0, str(ROOT / "docs/tools"))
import figures  # noqa: E402
DOC = ChapterDoc("07-cameras")
DK = [round(-0.03 + 0.005 * i, 3) for i in range(13)]


ALT = ("Straightness of edges in pixels against a change of k1 from minus 0.03 to plus 0.03. On synthetic straight lines the curve is a shallow bowl with its lowest point at 0, "
       "about 0.025 px deep. On edges of real images it falls slowly over the whole range and has no lowest point inside it.")


def scan(d):
    """Figure 7.7 and its table."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#d9d9d6"})
    v = d["cameras"]["cam0"]["k1scan"]; fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.axvline(0, color="#636363", ls=":", lw=1); ax.annotate("calibrated value", (0, .433), (4, 0), textcoords="offset points", va="center")
    for key, colour, mark, name in (("synthetic_px", "#1f6fc9", "o", "synthetic\nlines"), ("real_px", "#d1551a", "s", "real edges")):
        ax.plot(DK, v[key], color=colour, marker=mark, ms=5, mec="w", mew=.8, lw=2, label=name)
    ax.set_ylim(.30, .44); ax.set_xticks([-.03, -.02, -.01, 0, .01, .02, .03], ["\u22120.03", "\u22120.02", "\u22120.01", "0", "+0.01", "+0.02", "+0.03"])
    ax.set_xlabel("change of $k_1$ from the calibrated value"); ax.set_ylabel("RMS off a great circle, 25th percentile (px)"); figures.label_ends(ax)
    table = "| change of k1 | synthetic lines (px) | real edges (px) |\n|---:|---:|---:|\n" + "\n".join(
        f"| {k:+.3f} | {a:.3f} | {b:.3f} |".replace("| -", "| −") for k, a, b in zip(DK, v["synthetic_px"], v["real_px"]))
    return fig, table


def calib(d):
    rows = []
    for c, v in d["cameras"].items():
        K, C = v["kalibr"], v["colmap"]
        rows.append(f"| {c} | Kalibr | | | {K['k'][0]:+.4f} | {K['f'][0]:.2f}, {K['f'][1]:.2f} | {K['c'][0]:.2f}, {K['c'][1]:.2f} |")
        rows.append(f"| | COLMAP | {v['C2']['p95_px']:.2f} ({v['C2']['max_px']:.1f}) | {v['C2']['p95_px_with_kalibr_principal_point']:.2f} | {C['k'][0]:+.4f} | {C['f'][0]:.2f}, {C['f'][1]:.2f} | {C['c'][0]:.2f}, {C['c'][1]:.2f} |")
    return ("| Camera | source | difference, 95th pct (max), px | with Kalibr's principal point | $k_1$ | $f_x, f_y$ (px) | $c_x, c_y$ (px) |\n"
            "|---|---|---:|---:|---:|---:|---:|\n" + "\n".join(rows)).replace("+-", "−").replace("| +", "| ").replace(" -0", " −0")


def straight(d):
    return ("| Camera | chains | raw image, median (px) | undistorted with Kalibr | with COLMAP |\n|---|---:|---:|---:|---:|\n"
            + "\n".join(f"| {c} | {v['k1scan']['chains']} | {v['chain_rms_p10_p25_p50']['raw'][2]:.3f} | {v['chain_rms_p10_p25_p50']['kalibr'][2]:.3f} | {v['chain_rms_p10_p25_p50']['colmap'][2]:.3f} |"
                        for c, v in d["cameras"].items()))


def colour(d):
    """Mean colour of the images relative to green, for Section 7.5: median (5th to 95th percentile)."""
    return ("| Camera | red / green | blue / green |\n|---|---:|---:|\n"
            + "\n".join(f"| {c} | " + " | ".join(f"{q[1]:.3f} ({q[0]:.2f}–{q[2]:.2f})" for q in (v["rg"], v["bg"])) + " |" for c, v in d["cameras"].items()))


if __name__ == "__main__":
    run = Path(sys.argv[1]); doc = DOC.read_text(); d = json.loads((run / "lines/full/lines.json").read_text())
    fig, tab = scan(d); doc = put(doc, "fig7-2-chart", figures.save(fig, ROOT / "docs/assets/ch07/k1scan", "../assets/ch07/k1scan", ALT).rstrip()); doc = put(doc, "fig7-2-table", tab)
    doc = put(doc, "calib-table", calib(d)); doc = put(doc, "straight-table", straight(d)); doc = put(doc, "colour-table", colour(d))
    if (run / "lines/full/figure.webp").exists():
        shutil.copy(run / "lines/full/figure.webp", ROOT / "docs/assets/ch07/undistort.webp")
    DOC.write_text(doc); print("updated", DOC)
