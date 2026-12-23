"""Write the Chapter 12 chart (inline SVG) and tables into docs/12-evaluating-a-3d-reconstruction/.

    python labs/ch12/chart.py RUNS_CH12

RUNS_CH12 holds evaluate/full/evaluate.json. Figure 12.3: precision at 5 and 10 cm against a shift of the map along x,
measured (solid, slots 1 and 2) and predicted from the unshifted geometry (dashed, same colours), labelled at the ends.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("12-evaluating-a-3d-reconstruction")


def shift(d):
    g = d["G1"]; rows = [dict(g["unshifted"], **{f"precision_{t}_pred": g["unshifted"][f"precision_{t}"] for t in (0.05, 0.1)})] + g["rows"]
    W, L, R, T, B, H = 640, 56, 150, 18, 44, 300
    x = lambda s: L + (W - L - R) * s / 0.2
    y = lambda v: T + (H - T - B) * (1 - v)
    o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f121t f121d">',
         '<title id="f121t">Precision of the map against a shift along x, measured and predicted</title>',
         '<desc id="f121d">' + " ".join(f"At a {r['shift_m'] * 100:.0f} cm shift, precision at 5 cm is {r['precision_0.05']:.3f} measured and {r['precision_0.05_pred']:.3f} predicted; at 10 cm, {r['precision_0.1']:.3f} and {r['precision_0.1_pred']:.3f}." for r in rows) + '</desc>']
    for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        o.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text class="tick" x="{L - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>')
    for s in (0, 0.05, 0.1, 0.15, 0.2):
        o.append(f'<text class="tick" x="{x(s):.1f}" y="{H - B + 16}" text-anchor="middle">{s * 100:.0f} cm</text>')
    o.append(f'<text class="tick" x="{(L + W - R) / 2:.1f}" y="{H - 6}" text-anchor="middle">shift of the map along x</text>')
    ends = []
    for t, cls in ((0.05, "s1"), (0.1, "s2")):
        pm = [(r["shift_m"], r[f"precision_{t}"]) for r in rows]; pp = [(r["shift_m"], r[f"precision_{t}_pred"]) for r in rows]
        o.append(f'<polyline class="line {cls}" points="{" ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in pm)}"/>')
        o.append(f'<polyline class="line {cls}" stroke-dasharray="5 4" points="{" ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in pp)}"/>')
        for a, b in pm:
            o.append(f'<circle class="dot {cls}" cx="{x(a):.1f}" cy="{y(b):.1f}" r="4"><title>precision at {t * 100:.0f} cm, shift {a * 100:.0f} cm: {b:.3f} measured</title></circle>')
        ends.append((y(pm[-1][1]), f"at {t * 100:.0f} cm", cls))
    ends.sort(); last = -1e9
    for yy, name, cls in ends:
        yy = max(yy, last + 14); last = yy
        o.append(f'<line class="line {cls}" x1="{W - R + 8}" x2="{W - R + 22}" y1="{yy:.1f}" y2="{yy:.1f}"/><text class="lab" x="{W - R + 28}" y="{yy + 4:.1f}">{name}</text>')
    o.append(f'<text class="tick" x="{W - R + 8}" y="{H - B - 4}">dashed: predicted</text>')
    o.append("</svg>")
    tab = ("| Shift | precision at 5 cm, measured | predicted | precision at 10 cm, measured | predicted | accuracy, measured | predicted |\n|---:|---:|---:|---:|---:|---:|---:|\n"
           + "\n".join(f"| {r['shift_m'] * 100:.0f} cm | {r['precision_0.05']:.3f} | {r['precision_0.05_pred']:.3f} | {r['precision_0.1']:.3f} | {r['precision_0.1_pred']:.3f} | "
                       f"{r['accuracy'] * 100:.2f} cm | {r.get('accuracy_pred', r['accuracy']) * 100:.2f} cm |" for r in rows))
    return "\n".join(o), tab


def official(d):
    o = d["official"]; out = "| Threshold | precision | recall | F-score |\n|---:|---:|---:|---:|\n"
    out += "\n".join(f"| {float(t) * 100:.0f} cm | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1_score']:.4f} |" for t, v in o.items())
    return out


def region(d):
    out = "| Reference | survey points | recall at 5 cm | at 10 cm | at 20 cm |\n|---|---:|---:|---:|---:|\n"
    return out + "\n".join(f"| {k} | {v['survey_points']:,} | {v['0.05']:.3f} | {v['0.1']:.3f} | {v['0.2']:.3f} |" for k, v in d["recall_by_region"].items())


def sampling(d):
    out = "| Map voxel | points | accuracy | precision at 5 cm | recall at 5 cm, within 15 m of the path |\n|---:|---:|---:|---:|---:|\n"
    return out + "\n".join(f"| {float(k) * 100:.0f} cm | {v['points']:,} | {v['accuracy'] * 100:.2f} cm | {v['precision_0_05']:.3f} | {v['recall_0_05_near']:.3f} |" for k, v in d["sampling"].items())


if __name__ == "__main__":
    d = json.loads((Path(sys.argv[1]) / "evaluate/full/evaluate.json").read_text()); doc = DOC.read_text(); svg, tab = shift(d)
    for k, v in (("fig12-1-chart", svg), ("fig12-1-table", tab), ("official-table", official(d)), ("region-table", region(d)), ("sampling-table", sampling(d))):
        doc = put(doc, k, v)
    DOC.write_text(doc); print("updated", DOC)
