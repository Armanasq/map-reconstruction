"""Write the Chapter 4 charts (inline SVG + tables) into docs/04-rotations-and-frames/ and copy Figure 4.2.

    python labs/ch04/chart.py RUNS_CH04

RUNS_CH04 holds extrinsic/full/, interp/, cov/ and frames.webp. Series colours are the validated categorical slots 1-2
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


def banana(c, s):
    W, H, T, B, gap = 640, 330, 18, 40, 40
    pw = (W - 2 * 40 - gap) / 2; o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f42t f42d">',
         '<title id="f42t">A point 20 m ahead seen from a pose with rotation uncertainty, Monte Carlo against first order</title>',
         '<desc id="f42d">Two panels, 10 and 30 degrees of rotation uncertainty, each with 600 Monte Carlo samples of the point in the sensor frame. '
         'The samples lie on an arc of radius 20 m around the sensor and their mean sits inside the arc. The first-order ellipse is a thin vertical bar at 20 m, '
         'with no extent along the ray.</desc>']
    for i, (key, span) in enumerate((("sr10", 14), ("sr30", 30))):
        row = c["rows"][1 + i]; p = s[key]; x0 = 40 + i * (pw + gap); ph = H - T - B
        # x axis: along the ray, from 20 - 1.6 span to 20 + 0.4 span; y axis: across, +- span; one scale for both
        xa, xb = 20 - 1.6 * span, 20 + 0.4 * span; ya, yb = -span, span
        sx = pw / (xb - xa); sy = ph / (yb - ya); k = min(sx, sy)
        X = lambda a: x0 + (a - xa) * k; Y = lambda b: T + ph / 2 - b * k
        o.append(f'<rect x="{x0:.1f}" y="{T}" width="{(xb - xa) * k:.1f}" height="{ph:.1f}" fill="none" class="grid"/>')
        for g in range(int(math.ceil(xa / 5) * 5), int(xb) + 1, 5 if span < 20 else 10):
            o.append(f'<text class="tick" x="{X(g):.1f}" y="{T + ph + 16:.1f}" text-anchor="middle">{g}</text>')
        o.append(f'<text class="tick" x="{X((xa + xb) / 2):.1f}" y="{H - 6}" text-anchor="middle">along the ray (m), σ = {row["sr_deg"]}°</text>')
        arc = " ".join(f"{X(20 * math.cos(t)):.1f},{Y(20 * math.sin(t)):.1f}" for t in np.linspace(-math.asin(min(1, span / 20)), math.asin(min(1, span / 20)), 80))
        o.append(f'<polyline class="ref dotted" points="{arc}"/>')
        for a, b in p[:, :2]:
            if xa <= a <= xb and ya <= b <= yb:
                o.append(f'<circle class="pt s1" cx="{X(a):.1f}" cy="{Y(b):.1f}" r="1.5"/>')
        sd = row["sd_across_m"]["first_order"]
        o.append(f'<ellipse class="line s2" cx="{X(20):.1f}" cy="{Y(0):.1f}" rx="{max(2 * 0.01 * k, 1.2):.1f}" ry="{2 * sd * k:.1f}" fill="none"/>')
        mx = 20 - row["mean_shift_m"]
        o.append(f'<circle class="dot s2" cx="{X(mx):.1f}" cy="{Y(0):.1f}" r="4.5"><title>Monte Carlo mean, {row["mean_shift_m"]:.2f} m inside the arc</title></circle>')
        o.append(f'<circle class="dot s1" cx="{X(20):.1f}" cy="{Y(0):.1f}" r="3"><title>the point without noise, 20 m ahead</title></circle>')
    o.append("</svg>")
    body = "\n".join(f"| {r['sr_deg']}° | {r['sd_across_m']['first_order']:.3g} | {r['sd_across_m']['mc']:.3g} | {r['sd_along_m']['first_order'] * 100:.3g} | {r['sd_along_m']['mc'] * 100:.3g} | "
                     f"{r['mean_shift_pred_m'] * 100:.3g} | {r['mean_shift_m'] * 100:.3g} | {r['frob_rel'] * 100:.2g} % |" for r in c["rows"])
    table = ("| Rotation σ | across the ray, first order (m) | across, Monte Carlo (m) | along the ray, first order (cm) | along, Monte Carlo (cm) | "
             "mean shift, closed form (cm) | mean shift, Monte Carlo (cm) | covariance difference |\n|---:|---:|---:|---:|---:|---:|---:|---:|\n" + body)
    return "\n".join(o), table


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
    svg, tab = banana(cv, smp); doc = put(doc, "fig4-2-chart", svg); doc = put(doc, "fig4-2-table", tab)
    doc = put(doc, "interp-table", interp_table(json.loads((run / "interp/interp.json").read_text())))
    (ROOT / "docs/assets/ch04").mkdir(parents=True, exist_ok=True); shutil.copy(run / "frames.webp", ROOT / "docs/assets/ch04/frames.webp")
    DOC.write_text(doc); print("updated", DOC)
