"""Write the Chapter 13 chart (inline SVG) and tables into docs/13-experiments-statistics-and-reproducibility/.

    python labs/ch13/chart.py RUNS_CH13

RUNS_CH13 holds floor/full/floor.json. Figure 13.1: bootstrap standard error of precision at 5 cm against block side,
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
                     f"{v['se_recall_A']:.5f} | {v['se_recall_diff']:.5f} | {v['mde_recall']:.5f} |" for s, v in sorted(b.items(), key=lambda kv: float(kv[0])))
    out += f"\n| points independent | | {i['precision_A']:.4f} | {i['precision_diff']:.4f} | {2.8 * i['precision_diff']:.4f} | {i['recall_A']:.5f} | | |"
    return out


def floor_table(d):
    return ("| Map | points | precision at 5 cm | recall at 5 cm, within 15 m of the path |\n|---|---:|---:|---:|\n"
            f"| A | {d['points_A']:,} | {d['A']['precision']:.4f} | {d['A']['recall']:.4f} |\n"
            f"| B | {d['points_B']:,} | {d['B']['precision']:.4f} | {d['B']['recall']:.4f} |\n"
            f"| A − B | | {d['diff']['precision']:+.4f} | {d['diff']['recall']:+.4f} |\n"
            f"| A − B in standard errors (10 m blocks) | | {d['N1']['z_precision']:+.2f} | {d['N1']['z_recall']:+.2f} |")


if __name__ == "__main__":
    d = json.loads((Path(sys.argv[1]) / "floor/full/floor.json").read_text()); doc = DOC.read_text()
    for k, v in (("fig13-1-chart", se_chart(d)), ("block-table", block_table(d)), ("floor-table", floor_table(d))):
        doc = put(doc, k, v)
    DOC.write_text(doc); print("updated", DOC)
