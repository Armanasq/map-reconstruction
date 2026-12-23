"""Write the Chapter 4 charts and tables into docs/04-rotations-and-frames/ and copy the picture of the frames.

    python labs/ch04/chart.py RUNS_CH04

RUNS_CH04 holds extrinsic/full/, interp/, cov/ and frames.webp (left as it is when absent: results/ch04 has the numbers only).
Figure 4.2 is drawn with matplotlib through docs/tools/figures.py; Figure 4.4 is an inline SVG. Series colours are the validated categorical slots 1-2
of Chapters 1-3, every series is labelled directly and the values are in tables.
"""
import json, math, shutil, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
sys.path.insert(0, str(ROOT / "docs/tools"))
import figures  # noqa: E402
DOC = ChapterDoc("04-rotations-and-frames")


def yaw(r):
    W, H, L, R, T, B = 640, 320, 56, 170, 20, 48
    rows = [(float(k[4:]), v) for k, v in r["variants"].items() if k.startswith("yaw_")]
    x = lambda d: L + (W - L - R) * (math.log10(d) - math.log10(0.07)) / (math.log10(250) - math.log10(0.07))
    y = lambda cm: T + (H - T - B) * (3 - math.log10(cm)) / 3.6                       # 1000 cm top, 0.25 cm bottom
    floor = r["variants"]["V0"]["median_all_m"] * 100
    o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f44t f44d">',
         '<title id="f44t">Median displacement and median distance to the survey against an extrinsic yaw error</title>',
         f'<desc id="f44d">Both axes logarithmic. The displacement of the median return grows in proportion to the error, from 0.7 cm at 0.1 degrees to 8.1 m at 180 degrees. '
         f'The median distance to the survey stays at the correct map\'s {floor:.1f} cm up to about 0.25 degrees, reaches 2.7 cm at 1 degree and only 72 cm at 180 degrees. Values in the table below.</desc>']
    for e in range(0, 4):
        v = 10 ** e; o.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text class="tick" x="{L - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{v:,}</text>')
    o.append(f'<text class="tick" x="{L - 8}" y="{T - 6}" text-anchor="end">cm</text>')
    for d in (0.1, 1, 10, 100):
        o.append(f'<text class="tick" x="{x(d):.1f}" y="{H - B + 18}" text-anchor="middle">{d:g}°</text>')
    o.append(f'<text class="tick" x="{(L + W - R) / 2:.1f}" y="{H - 8}" text-anchor="middle">yaw error of the extrinsic</text>')
    o.append(f'<line class="ref" x1="{L}" x2="{W - R}" y1="{y(floor):.1f}" y2="{y(floor):.1f}"/>')
    ends = [(y(floor), "correct map", "ref")]
    for key, f, cls, name in (("median_displacement_m", 100, "s2", "displacement"), ("median_all_m", 100, "s1", "distance to survey")):
        pts = [(d, v[key] * f) for d, v in rows]
        o.append(f'<polyline class="line {cls}" points="{" ".join(f"{x(d):.1f},{y(c):.1f}" for d, c in pts)}"/>')
        for d, c in pts:
            o.append(f'<circle class="dot {cls}" cx="{x(d):.1f}" cy="{y(c):.1f}" r="4"><title>{d:g}°, {name}: {c:.3g} cm</title></circle>')
        ends.append((y(pts[-1][1]), name, cls))
    ends.sort(); last = -1e9
    for yy, name, cls in ends:
        yy = max(yy, last + 14); last = yy
        mark = f'<line class="{cls if cls == "ref" else "line " + cls}" x1="{W - R + 8}" x2="{W - R + 22}" y1="{yy:.1f}" y2="{yy:.1f}"/>'
        o.append(f'{mark}<text class="lab" x="{W - R + 28}" y="{yy + 4:.1f}">{name}</text>')
    o.append("</svg>")
    body = "\n".join(f"| {d:g}° | {v['median_displacement_m'] * 100:.3g} | {v['median_all_m'] * 100:.3g} | {v['share_le_10cm'] * 100:.1f} % | {v['share_beyond_2m'] * 100:.2f} % |" for d, v in rows)
    table = "| Yaw error | median displacement (cm) | median distance to survey (cm) | within 10 cm | beyond 2 m |\n|---:|---:|---:|---:|---:|\n" + body
    return "\n".join(o), table


ALT = ("Two panels to one scale, for 10 and 30 degrees of rotation uncertainty, with the sensor at the origin and a point 20 m ahead along the ray. "
       "The 600 samples, seen from above, fill a thin crescent along the circle of radius 20 m at 10 degrees and most of the front half of the disc at 30 degrees. "
       "The first-order ellipse is a straight bar across the ray through the point, 7 m and 21 m long to each side. The mean of the samples, a cross, "
       "sits on the ray 0.6 m and 4.9 m short of the point.")


def banana(c, s):
    """Figure 4.2: samples, first-order ellipse and mean for two uncertainties, both panels to one scale; and the table."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#d9d9d6",
                         "axes.titlelocation": "left", "axes.titlesize": 10})
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.4), sharex=True, sharey=True); lim = 23
    for ax, key, row in zip(axes, ("sr10", "sr30"), c["rows"][1:]):
        p = s[key]; t = np.linspace(-np.pi, np.pi, 361); two_sd = 2 * row["sd_across_m"]["first_order"]
        if np.abs(p[:, :2]).max() > lim:
            raise ValueError("a sample lies outside the drawing")
        ax.plot(20 * np.cos(t), 20 * np.sin(t), "--", color="#636363", lw=1, label="20 m from the sensor")
        ax.plot(p[:, 0], p[:, 1], ".", color="#1f6fc9", ms=4, alpha=.6, mew=0, label="samples")
        ax.plot([20, 20], [-two_sd, two_sd], color="#d1551a", lw=2.5, solid_capstyle="round", label="first order, 2σ")
        ax.plot(20 - row["mean_shift_m"], 0, "X", color="#0a8f73", ms=9, mec="w", mew=1, label="mean of the samples")
        ax.plot(0, 0, "o", color="#161616", ms=4); ax.annotate("sensor", (0, 0), (0, -5), textcoords="offset points", ha="center", va="top")
        ax.set_aspect("equal"); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_xticks(range(-20, 21, 10)); ax.set_yticks(range(-20, 21, 10))
        ax.set_title(f"σ = {row['sr_deg']}° per axis"); ax.set_xlabel("along the ray (m)")
    axes[0].set_ylabel("across the ray (m)"); key = axes[0].legend(loc="center", bbox_to_anchor=(.46, .27), frameon=False)
    key.legend_handles[1].set_markersize(8); key.legend_handles[1].set_alpha(1)
    body = "\n".join(f"| {r['sr_deg']}° | {r['sd_across_m']['first_order']:.3g} | {r['sd_across_m']['mc']:.3g} | {r['sd_along_m']['first_order'] * 100:.3g} | {r['sd_along_m']['mc'] * 100:.3g} | "
                     f"{r['mean_shift_pred_m'] * 100:.3g} | {r['mean_shift_m'] * 100:.3g} | {r['frob_rel'] * 100:.2g} % |" for r in c["rows"])
    table = ("| Rotation σ | across the ray, first order (m) | across, Monte Carlo (m) | along the ray, first order (cm) | along, Monte Carlo (cm) | "
             "mean shift, closed form (cm) | mean shift, Monte Carlo (cm) | covariance difference |\n|---:|---:|---:|---:|---:|---:|---:|---:|\n" + body)
    return fig, table


def interp_table(r):
    mid = r["mid"]["median_mm_deg"]
    rows = "\n".join(f"| {row['dt_s']:.1f} s | {mid[str(row['k'])][0]:.3g} | {mid[str(row['k'])][1]:.3g} | {row['pos_mm']['median']:.3g} | {row['pos_mm']['p95']:.3g} | "
                     f"{row['rot_deg']['median']:.3g} | {row['rot_deg']['p95']:.3g} |" for row in r["rows"])
    return ("| Pose spacing | midpoint, position (mm) | midpoint, rotation (°) | all dropped, position median (mm) | position 95th pct (mm) | "
            "all dropped, rotation median (°) | rotation 95th pct (°) |\n|---:|---:|---:|---:|---:|---:|---:|\n" + rows)


if __name__ == "__main__":
    run = Path(sys.argv[1]); doc = DOC.read_text()
    svg, tab = yaw(json.loads((run / "extrinsic/full/extrinsic.json").read_text())); doc = put(doc, "fig4-4-chart", svg); doc = put(doc, "fig4-4-table", tab)
    cv = json.loads((run / "cov/cov.json").read_text()); smp = np.load(run / "cov/samples.npz")
    fig, tab = banana(cv, smp); doc = put(doc, "fig4-2-chart", figures.save(fig, ROOT / "docs/assets/ch04/uncertainty", "../assets/ch04/uncertainty", ALT).rstrip()); doc = put(doc, "fig4-2-table", tab)
    doc = put(doc, "interp-table", interp_table(json.loads((run / "interp/interp.json").read_text())))
    if (run / "frames.webp").exists():
        shutil.copy(run / "frames.webp", ROOT / "docs/assets/ch04/frames.webp")
    DOC.write_text(doc); print("updated", DOC)
