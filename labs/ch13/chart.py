"""Write the Chapter 13 chart (inline SVG) and tables into docs/13-experiments-statistics-and-reproducibility/.

    python labs/ch13/chart.py RUNS_CH13

RUNS_CH13 holds floor/full/floor.json and replicates/full/replicates.json. Figure 13.3: bootstrap standard error of precision at 5 cm against block side,
for map A alone (slot 1) and for the paired difference A - B (slot 2), with the binomial error of A as a dashed
reference. Logarithmic y axis: the values span more than two orders of magnitude.
"""
import json, sys
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("13-experiments-statistics-and-reproducibility")


def se_chart(d):
    b = d["by_block"]; sides = sorted(b, key=float); iid = d["se_iid"]["precision_A"]
    lo, hi = 1e-4, 1e-1
    W, L, R, T, B, H = 640, 64, 190, 18, 44, 300
    x = lambda s: L + 20 + (W - L - R - 40) * (float(s) - 5) / 15
    y = lambda v: T + (H - T - B) * (np.log10(hi) - np.log10(v)) / (np.log10(hi) - np.log10(lo))
    o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f131t f131d">',
         '<title id="f131t">Standard error of precision at 5 cm against block side, on a logarithmic scale</title>',
         '<desc id="f131d">' + " ".join(f"With {s} m blocks the standard error is {b[s]['se_precision_A']:.4f} for map A and {b[s]['se_precision_diff']:.5f} for the difference A minus B." for s in sides)
         + f" Treating points as independent gives {iid:.5f}.</desc>"]
    for v in (1e-4, 1e-3, 1e-2, 1e-1):
        o.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text class="tick" x="{L - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:g}</text>')
    for s in sides:
        o.append(f'<text class="tick" x="{x(s):.1f}" y="{H - B + 16}" text-anchor="middle">{s} m</text>')
    o.append(f'<text class="tick" x="{(L + W - R) / 2:.1f}" y="{H - 6}" text-anchor="middle">side of the square blocks</text>')
    o.append(f'<line class="ref" x1="{L}" x2="{W - R}" y1="{y(iid):.1f}" y2="{y(iid):.1f}"/>')
    ends = [(y(iid), "points independent", None)]
    for key, name, cls in (("se_precision_A", "map A", "s1"), ("se_precision_diff", "difference A − B", "s2")):
        pts = [(x(s), y(b[s][key]), s, b[s][key]) for s in sides]
        o.append(f'<polyline class="line {cls}" points="{" ".join(f"{a:.1f},{c:.1f}" for a, c, _, _ in pts)}"/>')
        for a, c, s, val in pts:
            o.append(f'<circle class="dot {cls}" cx="{a:.1f}" cy="{c:.1f}" r="4"><title>{name}, {s} m blocks: {val:.4f}</title></circle>')
        ends.append((pts[-1][1], name, cls))
    ends.sort(key=lambda e: e[0]); last = -1e9
    for yy, name, cls in ends:
        yy = max(yy, last + 14); last = yy
        mark = f'<line class="line {cls}" x1="{W - R + 8}" x2="{W - R + 22}" y1="{yy:.1f}" y2="{yy:.1f}"/>' if cls else f'<line class="ref" x1="{W - R + 8}" x2="{W - R + 22}" y1="{yy:.1f}" y2="{yy:.1f}"/>'
        o.append(mark + f'<text class="lab" x="{W - R + 28}" y="{yy + 4:.1f}">{name}</text>')
    o.append(f'<text class="tick" x="{L - 6}" y="{T - 6}" text-anchor="end">log scale</text>')
    o.append("</svg>")
    return "\n".join(o)


def block_table(d):
    b = d["by_block"]; i = d["se_iid"]
    out = ("| Blocks | number | SE precision, A | SE precision, A − B | MDE precision | SE recall, A | SE recall, A − B | MDE recall |\n"
           "|---|---:|---:|---:|---:|---:|---:|---:|\n")
    out += "\n".join(f"| {s} m | {v['blocks']:,} | {v['se_precision_A']:.4f} | {v['se_precision_diff']:.4f} | {v['mde_precision']:.4f} | "
                     f"{v['se_recall_A']:.4f} | {v['se_recall_diff']:.4f} | {v['mde_recall']:.4f} |" for s, v in sorted(b.items(), key=lambda kv: float(kv[0])))
    out += f"\n| points independent | | {i['precision_A']:.4f} | {i['precision_diff']:.4f} | {2.8 * i['precision_diff']:.4f} | {i['recall_A']:.4f} | | |"
    return out


def floor_table(d):
    return ("| Map | points | precision at 5 cm | recall at 5 cm, within 15 m of the path |\n|---|---:|---:|---:|\n"
            f"| A | {d['points_A']:,} | {d['A']['precision']:.4f} | {d['A']['recall']:.4f} |\n"
            f"| B | {d['points_B']:,} | {d['B']['precision']:.4f} | {d['B']['recall']:.4f} |\n"
            f"| A − B | | {d['diff']['precision']:+.4f} | {d['diff']['recall']:+.4f} |\n"
            f"| A − B in standard errors (10 m blocks) | | {d['N1']['z_precision']:+.2f} | {d['N1']['z_recall']:+.2f} |")


def replicate_table(r):
    """Section 13.4: for every design the spread of equal maps against the 10 m bootstrap."""
    out = ("| Sweeps | score | spread of a difference | 10 m bootstrap error | pairs called different | MDE from the spread |\n"
           "|---|---|---:|---:|---:|---:|")
    for name, sweeps in (("walk", "340"), ("stretch", "50")):
        for metric in ("precision", "recall"):
            for tau in ("0.03", "0.05", "0.1"):
                b = r["designs"][name][metric][tau]["blocks"]["10"]; spread = b["factor"] * b["error"]
                out += (f"\n| {sweeps} | {metric}, {100 * float(tau):.0f} cm | {spread:.4f} | {b['error']:.4f} | "
                        f"{100 * b['false_alarms']:.0f} % | {2.8 * spread:.4f} |")
    return out


def factor_chart(r):
    """Figure 13.1: spread over 10 m error with its 95 % range, one row per design."""
    rows = [(d, m, t, r["designs"][d][m][t]["blocks"]["10"]) for d in ("walk", "stretch") for m in ("precision", "recall") for t in ("0.03", "0.05", "0.1")]
    top = max(4.0, *(b["factor_range"][1] for *_, b in rows)); W, L, R, T, H = 640, 150, 60, 30, 30 + 24 * len(rows) + 24 + 44
    x = lambda v: L + (W - L - R) * v / top; names = dict(walk="340 sweeps per map", stretch="50 sweeps per map")
    o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f132t f132d">',
         '<title id="f132t">Spread of equal maps divided by the error of the 10 m bootstrap</title>',
         '<desc id="f132d">' + " ".join(f"{names[d]}, {m} at {100 * float(t):.0f} cm: {b['factor']:.2f}, 95 % range {b['factor_range'][0]:.2f} to {b['factor_range'][1]:.2f}." for d, m, t, b in rows) + "</desc>"]
    y0, y1 = T, H - 44
    for v in range(int(top) + 1):
        o.append(f'<line class="{"ref" if v == 1 else "grid"}" x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{y0}" y2="{y1}"/><text class="tick" x="{x(v):.1f}" y="{y1 + 16}" text-anchor="middle">{v}</text>')
    o.append(f'<text class="tick" x="{x(top / 2):.1f}" y="{y1 + 36}" text-anchor="middle">spread of equal maps / 10 m bootstrap error (1 would be right)</text>')
    for i, (d, m, t, b) in enumerate(rows):
        y = T + 14 + 24 * i + (24 if i >= 6 else 0); c = "s1" if m == "precision" else "s2"; lo, hi = b["factor_range"]
        if i % 6 == 0:
            o.append(f'<text class="lab" x="4" y="{y - 14}">{names[d]}</text>')
        o.append(f'<text class="tick" x="{L - 10}" y="{y + 4}" text-anchor="end">{m}, {100 * float(t):.0f} cm</text><line class="line {c}" x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{y}" y2="{y}"/>'
                 f'<circle class="dot {c}" cx="{x(b["factor"]):.1f}" cy="{y}" r="4"><title>{b["factor"]:.2f} ({lo:.2f} to {hi:.2f})</title></circle>'
                 f'<text class="tick" x="{W - R + 8}" y="{y + 4}">{b["factor"]:.2f}</text>')
    return "\n".join(o + ["</svg>"])


def own_table(r):
    """Section 13.3: map A against changed copies of itself, each with the error of its own pair."""
    out = ("| Change of map A | effect on precision at 5 cm | $\\sigma_\\Delta$ of this pair, 10 m blocks | MDE | with 40 m blocks |\n|---|---:|---:|---:|---:|")
    for k, name in (("own_moved_1cm", "moved by 1 cm"), ("own_moved_2cm", "moved by 2 cm"), ("own_voxels_2cm", "2 cm voxels instead of 1 cm")):
        v = r["own"][k]; out += f"\n| {name} | {v['effect']:+.4f} | {v['error_10m']:.4f} | {2.8 * v['error_10m']:.4f} | {2.8 * v['error_40m']:.4f} |"
    return out.replace("-0.", "−0.")


if __name__ == "__main__":
    d = json.loads((Path(sys.argv[1]) / "floor/full/floor.json").read_text()); r = json.loads((Path(sys.argv[1]) / "replicates/full/replicates.json").read_text()); doc = DOC.read_text()
    for k, v in (("fig13-1-chart", se_chart(d)), ("block-table", block_table(d)), ("floor-table", floor_table(d)),
                 ("replicate-table", replicate_table(r)), ("own-table", own_table(r)), ("fig13-2-chart", factor_chart(r))):
        doc = put(doc, k, v)
    DOC.write_text(doc); print("updated", DOC)
