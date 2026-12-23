"""Write the Chapter 14 chart (inline SVG) and tables into docs/14-motion-distortion-and-de-skewing/.

    python labs/ch14/chart.py RUNS_CH14

RUNS_CH14 holds deskew/full/deskew.json. Figure 14.7: precision at 5 cm against the survey by range band, for the
per-return de-skew, constant velocity, one pose per sweep and the 50 ms late control, labelled at the line ends.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("14-motion-distortion-and-de-skewing")
NAMES = dict(single="one pose per sweep", bins2="2 time bins", bins5="5 time bins", bins10="10 time bins", bins25="25 time bins",
             cv="constant velocity", point="pose per return", late50="pose per return, 50 ms late")


def precision_chart(d):
    V = d["V"]; bands = list(V["point"]["by_band"]); n = len(bands)
    W, L, R, T, B, H = 640, 52, 200, 18, 44, 300
    x = lambda i: L + 20 + (W - L - R - 40) * i / (n - 1)
    y = lambda v: T + (H - T - B) * (1 - v)
    o = [f'<svg class="chart" viewBox="0 -8 {W} {H + 8}" role="img" aria-labelledby="f141t f141d">',
         '<title id="f141t">Precision at 5 cm against the survey, by range band, for four ways of placing the returns</title>',
         '<desc id="f141d">' + " ".join(f"{NAMES[m].capitalize()}: " + ", ".join(f"{b} {V[m]['by_band'][b]['precision']:.3f}" for b in bands) + "." for m in ("point", "cv", "single", "late50")) + '</desc>']
    o.append('<text class="tick" x="0" y="4">precision</text>')
    for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        o.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text class="tick" x="{L - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>')
    for i, b in enumerate(bands):
        o.append(f'<text class="tick" x="{x(i):.1f}" y="{H - B + 16}" text-anchor="middle">{b}</text>')
    o.append(f'<text class="tick" x="{(L + W - R) / 2:.1f}" y="{H - 6}" text-anchor="middle">range of the return</text>')
    ends = []
    for m, cls, dash in (("point", "s1", ""), ("cv", "s2", ""), ("single", "s3", ""), ("late50", "s1", ' stroke-dasharray="5 4"')):
        pts = [(x(i), y(V[m]["by_band"][b]["precision"]), b, V[m]["by_band"][b]["precision"]) for i, b in enumerate(bands)]
        o.append(f'<polyline class="line {cls}"{dash} points="{" ".join(f"{a:.1f},{c:.1f}" for a, c, _, _ in pts)}"/>')
        for a, c, b, v in pts:
            o.append(f'<circle class="dot {cls}" cx="{a:.1f}" cy="{c:.1f}" r="4"><title>{NAMES[m]}, {b}: {v:.3f}</title></circle>')
        ends.append((pts[-1][1], NAMES[m], cls, dash))
    ends.sort(); last = -1e9
    for yy, name, cls, dash in ends:
        yy = max(yy, last + 14); last = yy
        o.append(f'<line class="line {cls}"{dash} x1="{W - R + 8}" x2="{W - R + 22}" y1="{yy:.1f}" y2="{yy:.1f}"/><text class="lab" x="{W - R + 28}" y="{yy + 4:.1f}">{name}</text>')
    o.append("</svg>")
    return "\n".join(o)


def displacement_table(d):
    A = d["A"]; bands = list(A["single"])
    out = "| Method | " + " | ".join(bands) + " |\n|---|" + "---:|" * len(bands) + "\n"
    return out + "\n".join(f"| {NAMES[m]} | " + " | ".join(f"{A[m][b]['median_mm']:.1f}<br>{A[m][b]['p99_mm']:.1f}" for b in bands) + " |" for m in A)


def choice_table(d):
    B, C = d["B"], d["C"]
    out = "| Method | consecutive sweeps, median | VILENS, median | VILENS, 90th percentile | closer to VILENS than per-return |\n|---|---:|---:|---:|---:|\n"
    return out + "\n".join(f"| {NAMES[m]} | {B[m]['median_mm']:.2f} mm | {C[m]['median_mm']:.2f} mm | {C[m]['p90_mm']:.1f} mm | "
                           + ("" if m == "point" else f"{1 - C[m]['point_better_share']:.0%}") + " |" for m in NAMES if m in C)


def validation_table(d):
    V = d["V"]; bands = list(V["point"]["by_band"])
    out = "| Method | median distance | precision at 5 cm | " + " | ".join(bands) + " |\n|---|---:|---:|" + "---:|" * len(bands) + "\n"
    return out + "\n".join(f"| {NAMES[m]} | {V[m]['median_mm']:.1f} mm | {V[m]['precision']:.3f} | "
                           + " | ".join(f"{V[m]['by_band'][b]['precision']:.3f}" for b in bands) + " |" for m in ("point", "cv", "single", "late50"))


if __name__ == "__main__":
    d = json.loads((Path(sys.argv[1]) / "deskew/full/deskew.json").read_text()); doc = DOC.read_text()
    for k, v in (("fig14-1-chart", precision_chart(d)), ("displacement-table", displacement_table(d)), ("choice-table", choice_table(d)),
                 ("validation-table", validation_table(d))):
        doc = put(doc, k, v)
    DOC.write_text(doc); print("updated", DOC)
