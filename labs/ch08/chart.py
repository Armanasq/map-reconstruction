"""Write the Chapter 8 chart (inline SVG) and tables into docs/08-inertial-sensing/.

    python labs/ch08/chart.py RUNS_CH08

RUNS_CH08 holds imu/full/imu.json. Three measured series in the validated categorical slots 1-3 and the white-noise
prediction as a dashed reference, all labelled at their ends; the values are also in a table.
"""
import json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("08-inertial-sensing")
H_ = [1, 2, 5, 10]


def white(t):
    """Median distance (m) that white noise alone gives, comparable with the medians of the runs. imu.json holds the error of one axis."""
    from labs.ch08.diag_axes import noise_median
    return noise_median(t)


def drift(d):
    m = d["D1"]["median_m"]; p = {str(t): white(t) for t in H_}
    W, L, R, T, B, H = 640, 60, 192, 34, 44, 336
    x = lambda t: L + (W - L - R) * (math.log10(t) - math.log10(0.8)) / (math.log10(12) - math.log10(0.8))
    y = lambda v: T + (H - T - B) * (2 - math.log10(v)) / 6                     # 100 m top, 1e-4 m bottom
    o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f81t f81d">',
         '<title id="f81t">Median position error of pure inertial integration against time</title>',
         '<desc id="f81d">Both axes logarithmic. Without bias correction the error grows from 12 cm at 1 s to 16 m at 10 s. '
         'With the sequence-mean biases removed it is 7 cm at 1 s and 1.1 m at 10 s. With the initial-velocity error also removed it is 8 mm at 1 s and 0.87 m at 10 s. '
         'White noise alone predicts 1.2 mm at 1 s and 19 cm at 10 s. Values in the table below.</desc>']
    o.append('<text class="tick" x="0" y="12">median position error</text>')
    for e in range(-4, 3):
        v = 10 ** e; lab = {-4: "0.1 mm", -3: "1 mm", -2: "1 cm", -1: "10 cm", 0: "1 m", 1: "10 m", 2: "100 m"}[e]
        o.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text class="tick" x="{L - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{lab}</text>')
    for t in H_:
        o.append(f'<text class="tick" x="{x(t):.1f}" y="{H - B + 16}" text-anchor="middle">{t} s</text>')
    o.append(f'<text class="tick" x="{(L + W - R) / 2:.1f}" y="{H - 6}" text-anchor="middle">time since the start of integration</text>')
    ends = []
    pts = [(t, p[str(t)]) for t in H_]
    o.append(f'<polyline class="ref" points="{" ".join(f"{x(t):.1f},{y(v):.1f}" for t, v in pts)}"/>'); ends.append((y(pts[-1][1]), "white noise only", "ref"))
    for key, cls, name in (("raw", "s1", "no bias correction"), ("corrected", "s2", "biases removed"), ("velocity_fitted", "s3", "bias and velocity removed")):
        pts = list(zip(H_, m[key]))
        o.append(f'<polyline class="line {cls}" points="{" ".join(f"{x(t):.1f},{y(v):.1f}" for t, v in pts)}"/>')
        for t, v in pts:
            o.append(f'<circle class="dot {cls}" cx="{x(t):.1f}" cy="{y(v):.1f}" r="4"><title>{name}, {t} s: {v:.3g} m</title></circle>')
        ends.append((y(pts[-1][1]), name, cls))
    ends.sort(); last = -1e9
    for yy, name, cls in ends:
        yy = max(yy, last + 14); last = yy
        mark = f'<line class="{cls if cls == "ref" else "line " + cls}" x1="{W - R + 8}" x2="{W - R + 22}" y1="{yy:.1f}" y2="{yy:.1f}"/>'
        o.append(f'{mark}<text class="lab" x="{W - R + 28}" y="{yy + 4:.1f}">{name}</text>')
    o.append("</svg>")
    f = lambda v: f"{v * 100:.3g} cm" if v < 1 else f"{v:.3g} m"
    table = ("| Time | no bias correction | biases removed | bias and velocity removed | white noise only |\n|---:|---:|---:|---:|---:|\n"
             + "\n".join(f"| {t} s | {f(m['raw'][i])} | {f(m['corrected'][i])} | {f(m['velocity_fitted'][i])} | {f(p[str(t)])} |" for i, t in enumerate(H_)))
    return "\n".join(o), table


def noise(d):
    n = d["N1"]; yaml = [2.2632861789099884e-4] * 3 + [1.1002607647952406e-3] * 3; meas = n["gyro"] + n["acc"]
    rows = [f"| {s} {a} | {v:.3g} | {y:.3g} | {r:.2f} |" for (s, a), v, y, r in zip([("gyroscope", c) for c in "xyz"] + [("accelerometer", c) for c in "xyz"], meas, yaml, n["ratio_to_yaml"])]
    return "| Axis | measured density | density in the file | ratio |\n|---|---:|---:|---:|\n" + "\n".join(rows)


if __name__ == "__main__":
    d = json.loads((Path(sys.argv[1]) / "imu/full/imu.json").read_text()); doc = DOC.read_text()
    svg, tab = drift(d); doc = put(doc, "fig8-1-chart", svg); doc = put(doc, "fig8-1-table", tab); doc = put(doc, "noise-table", noise(d))
    DOC.write_text(doc); print("updated", DOC)
