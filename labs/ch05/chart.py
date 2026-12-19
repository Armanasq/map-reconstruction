"""Write the Chapter 5 chart (inline SVG) and tables into docs/05-geometry-of-3d-data/ and copy Figure 5.1.

    python labs/ch05/chart.py RUNS_CH05

RUNS_CH05 holds classify/full/classify.json, geometry/geometry.json and labels.webp. Two series in the validated
categorical slots 1-2, labelled in a legend row and at each bar; the values are also in a table.
"""
import json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("05-geometry-of-3d-data")
CLS = ("planar", "edge", "thin", "vegetated", "all")


def filters(g):
    W, L, R, T, row = 640, 92, 60, 34, 46
    H = T + row * len(CLS) + 34
    x = lambda p: L + (W - L - R) * p / 0.7
    o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f52t f52d">',
         '<title id="f52t">Share of each structure class removed by two outlier filters</title>',
         '<desc id="f52d">Horizontal bars, two per class. Statistical outlier removal takes 0.3 % of planar points, 2.4 % of edge, '
         '47 % of thin and 1.6 % of vegetated. Radius outlier removal takes 2.1 %, 8.0 %, 64 % and 7.8 %. Values in the table below.</desc>']
    for p in (0, 0.2, 0.4, 0.6):
        o.append(f'<line class="grid" x1="{x(p):.1f}" x2="{x(p):.1f}" y1="{T - 4}" y2="{T + row * len(CLS)}"/>'
                 f'<text class="tick" x="{x(p):.1f}" y="{T + row * len(CLS) + 16}" text-anchor="middle">{p * 100:.0f} %</text>')
    for j, (cls, name) in enumerate((("s1", "statistical (16 neighbours, mean + 2 sd)"), ("s2", "radius (fewer than 8 within 10 cm)"))):
        lx = L + j * 260
        o.append(f'<rect class="bar {cls}" x="{lx}" y="6" width="14" height="10"/><text class="lab" x="{lx + 20}" y="15">{name}</text>')
    for i, c in enumerate(CLS):
        y0 = T + i * row
        o.append(f'<text class="lab" x="{L - 10}" y="{y0 + row / 2 + 2:.1f}" text-anchor="end">{c}</text>')
        for j, (key, cls) in enumerate((("sor_removed", "s1"), ("ror_removed", "s2"))):
            v = g["filters"][c][key]; y = y0 + 6 + j * 17
            o.append(f'<rect class="bar {cls}" x="{L}" y="{y}" width="{max(x(v) - L, 1.5):.1f}" height="14"><title>{c}, {key[:3].upper()}: {v * 100:.2f} %</title></rect>'
                     f'<text class="tick" x="{max(x(v), L + 1.5) + 5:.1f}" y="{y + 11}">{v * 100:.2g} %</text>')
    o.append("</svg>")
    table = "| Class | points | removed by SOR | removed by ROR |\n|---|---:|---:|---:|\n" + "\n".join(
        f"| {c} | {g['filters'][c]['n']:,} | {g['filters'][c]['sor_removed'] * 100:.2f} % | {g['filters'][c]['ror_removed'] * 100:.2f} % |" for c in CLS)
    return "\n".join(o), table


def voxel(g):
    v = g["voxel"]
    return ("| Class | kept at 10 cm | predicted, by counting | kept at 20 cm | predicted |\n|---|---:|---:|---:|---:|\n"
            + "\n".join(f"| {c} | {v['0.1'][c] * 100:.1f} % | {p1} | {v['0.2'][c] * 100:.1f} % | {p2} |" for c, p1, p2 in
                        (("planar", "16 %", "4 %"), ("edge", "", ""), ("thin", "40 %", "20 %"), ("vegetated", "", ""), ("all", "", ""))))


def knn(g):
    k = g["knn"]; rows = "\n".join(f"| {r['n']:,} | {r['build_s']:.3g} s | {r['query_s_per_point'] * 1e6:.2g} µs |" for r in k["rows"])
    return ("| Points in the tree | build | one nearest-neighbour query |\n|---:|---:|---:|\n" + rows
            + f"\n| {g['G3']['n']:,} (the whole survey) | {k['build_s_full']:.2g} s | {k['query_s_per_point'] * 1e6:.2g} µs |"
            + f"\n| the same, brute force, no tree | none | {k['brute_s_per_point']:.2g} s |")


def mesh(g):
    m = g["mesh"]
    return ("| Measure | Value |\n|---|---:|\n"
            f"| vertices, triangles | {m['vertices']:,}, {m['triangles']:,} |\n| edges | {m['edges']:,} |\n"
            f"| boundary edges (one triangle) | {m['boundary_edges']:,} |\n| non-manifold edges (three or more) | {m['nonmanifold_edges']} |\n"
            f"| edge-connected components | {g['G2']['components']:,} |\n| triangles of zero area | {m['degenerate_triangles']:,} |\n"
            f"| median edge length | {m['edge_length_p50_m'] * 100:.2f} cm |\n| aspect ratio R / 2r, median and 99th percentile | {m['aspect_p50']:.2f}, {m['aspect_p99']:.1f} |\n"
            f"| triangles with an angle under 10° | {m['share_min_angle_below_10deg'] * 100:.1f} % |")


def confusion(c):
    names = ("planar", "edge", "thin", "vegetated"); out = []
    for split in ("train", "test"):
        cm = c[split]["confusion_rows_true_planar_edge_thin_veg_cols_pred_0to4"]
        out.append(f"**{'Training' if split == 'train' else 'Test'} scene** (rows: true class; columns: label given)\n\n"
                   "| | planar | edge | thin | vegetated | recall |\n|---|---:|---:|---:|---:|---:|\n"
                   + "\n".join(f"| {n} | " + " | ".join(f"{v:,}" for v in r[1:]) + f" | {c[split]['recall'][n]:.3f} |" for n, r in zip(names, cm)))
    return "\n\n".join(out)


if __name__ == "__main__":
    run = Path(sys.argv[1]); doc = DOC.read_text()
    g = json.loads((run / "geometry/geometry.json").read_text()); c = json.loads((run / "classify/full/classify.json").read_text())
    svg, tab = filters(g); doc = put(doc, "fig5-2-chart", svg); doc = put(doc, "fig5-2-table", tab)
    doc = put(doc, "voxel-table", voxel(g)); doc = put(doc, "knn-table", knn(g)); doc = put(doc, "mesh-table", mesh(g)); doc = put(doc, "confusion", confusion(c))
    (ROOT / "docs/assets/ch05").mkdir(parents=True, exist_ok=True); shutil.copy(run / "labels.webp", ROOT / "docs/assets/ch05/labels.webp")
    DOC.write_text(doc); print("updated", DOC)
