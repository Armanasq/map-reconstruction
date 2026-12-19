"""Write the Chapter 7 chart (inline SVG) and tables into docs/07-cameras/ and copy Figure 7.1.

    python labs/ch07/chart.py RUNS_CH07

RUNS_CH07 holds lines/full/lines.json and lines/full/figure.webp. Two series in the validated categorical slots 1-2,
labelled at their ends; the values are also in a table.
"""
import json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("07-cameras")
DK = [round(-0.03 + 0.005 * i, 3) for i in range(13)]


def scan(d):
    v = d["cameras"]["cam0"]["k1scan"]; W, L, R, T, B, H = 640, 56, 150, 18, 44, 290
    lo, hi = 0.30, 0.44
    x = lambda k: L + (W - L - R) * (k + 0.03) / 0.06
    y = lambda s: T + (H - T - B) * (hi - s) / (hi - lo)
    o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f72t f72d">',
         '<title id="f72t">Straightness of edges against a change of the first distortion coefficient, cam0</title>',
         '<desc id="f72d">25th percentile of edge straightness in pixels as k1 is moved from minus 0.03 to plus 0.03 around the calibrated value. '
         f'On 300 synthetic straight lines the curve has its minimum at 0 and changes by about 0.025 px over the whole range. On {v["chains"]} edge chains '
         'from 30 real images it falls steadily towards plus 0.03 and has no minimum inside the range. Values in the table below.</desc>']
    for s in (0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.44):
        o.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(s):.1f}" y2="{y(s):.1f}"/><text class="tick" x="{L - 6}" y="{y(s) + 4:.1f}" text-anchor="end">{s:.2f}</text>')
    o.append(f'<text class="tick" x="{L - 6}" y="{T - 6}" text-anchor="end">px</text>')
    for k in (-0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03):
        o.append(f'<text class="tick" x="{x(k):.1f}" y="{H - B + 16}" text-anchor="middle">{k:+.2f}</text>'.replace("+0.00", "0").replace(">-", ">−"))
    o.append(f'<text class="tick" x="{(L + W - R) / 2:.1f}" y="{H - 6}" text-anchor="middle">change of k1 from the calibrated value</text>')
    o.append(f'<line class="ref dotted" x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{T}" y2="{H - B}"/>')
    ends = []
    for key, cls, name in (("synthetic_px", "s1", "synthetic lines"), ("real_px", "s2", "real edges")):
        pts = list(zip(DK, v[key]))
        o.append(f'<polyline class="line {cls}" points="{" ".join(f"{x(k):.1f},{y(s):.1f}" for k, s in pts)}"/>')
        for k, s in pts:
            o.append(f'<circle class="dot {cls}" cx="{x(k):.1f}" cy="{y(s):.1f}" r="3.5"><title>{name}, k1 {k:+.3f}: {s:.3f} px</title></circle>')
        ends.append((y(pts[-1][1]), name, cls))
    ends.sort(); last = -1e9
    for yy, name, cls in ends:
        yy = max(yy, last + 14); last = yy
        o.append(f'<line class="line {cls}" x1="{W - R + 8}" x2="{W - R + 22}" y1="{yy:.1f}" y2="{yy:.1f}"/><text class="lab" x="{W - R + 28}" y="{yy + 4:.1f}">{name}</text>')
    o.append("</svg>")
    table = "| change of k1 | synthetic lines (px) | real edges (px) |\n|---:|---:|---:|\n" + "\n".join(
        f"| {k:+.3f} | {a:.3f} | {b:.3f} |".replace("| -", "| −") for k, a, b in zip(DK, v["synthetic_px"], v["real_px"]))
    return "\n".join(o), table


def calib(d):
    rows = []
    for c, v in d["cameras"].items():
        K, C = v["kalibr"], v["colmap"]
        rows.append(f"| {c} | Kalibr | {K['f'][0]:.2f}, {K['f'][1]:.2f} | {K['c'][0]:.2f}, {K['c'][1]:.2f} | {K['k'][0]:+.4f} | | |")
        rows.append(f"| | COLMAP | {C['f'][0]:.2f}, {C['f'][1]:.2f} | {C['c'][0]:.2f}, {C['c'][1]:.2f} | {C['k'][0]:+.4f} | **{v['C2']['p95_px']:.2f}** ({v['C2']['max_px']:.1f}) | {v['C2']['p95_px_with_kalibr_principal_point']:.2f} |")
    return ("| Camera | source | $f_x, f_y$ (px) | $c_x, c_y$ (px) | $k_1$ | C2: difference, 95th pct (max), px | with Kalibr's principal point |\n"
            "|---|---|---:|---:|---:|---:|---:|\n" + "\n".join(rows)).replace("+-", "−").replace("| +", "| ").replace(" -0", " −0")


def straight(d):
    return ("| Camera | chains | raw image, median (px) | undistorted with Kalibr | with COLMAP | colour R/G, median (5th–95th pct) | B/G |\n|---|---:|---:|---:|---:|---:|---:|\n"
            + "\n".join(f"| {c} | {v['k1scan']['chains']} | {v['chain_rms_p10_p25_p50']['raw'][2]:.3f} | {v['chain_rms_p10_p25_p50']['kalibr'][2]:.3f} | {v['chain_rms_p10_p25_p50']['colmap'][2]:.3f} | "
                        f"{v['rg'][1]:.3f} ({v['rg'][0]:.2f}–{v['rg'][2]:.2f}) | {v['bg'][1]:.3f} ({v['bg'][0]:.2f}–{v['bg'][2]:.2f}) |" for c, v in d["cameras"].items()))


if __name__ == "__main__":
    run = Path(sys.argv[1]); doc = DOC.read_text(); d = json.loads((run / "lines/full/lines.json").read_text())
    svg, tab = scan(d); doc = put(doc, "fig7-2-chart", svg); doc = put(doc, "fig7-2-table", tab)
    doc = put(doc, "calib-table", calib(d)); doc = put(doc, "straight-table", straight(d))
    (ROOT / "docs/assets/ch07").mkdir(parents=True, exist_ok=True); shutil.copy(run / "lines/full/figure.webp", ROOT / "docs/assets/ch07/undistort.webp")
    DOC.write_text(doc); print("updated", DOC)
