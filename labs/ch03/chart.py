"""Write the Chapter 3 charts (inline SVG + tables) into docs/03-mathematical-toolkit/ and the sparsity figure into
docs/assets/ch03/.

    python labs/ch03/chart.py RUNS_CH03

RUNS_CH03 holds crb/, robust/, fp32/, lm/ and graph/ from the labs (full runs). Series colours are the validated
categorical slots 1-3 of Chapters 1 and 2; every series carries a direct label and the values are in a table.
"""
import json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("03-mathematical-toolkit")


def pow10(k):
    return "10" + "".join("\u207b" if c == "-" else "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"[int(c)] for c in str(k))


def hist(w):
    """Wall residuals, 1 cm bins, log count axis, against a Gaussian with the robust centre and scale."""
    W, H, L, R, T, B = 640, 300, 52, 150, 20, 46
    e, c = [v * 100 for v in w["hist"]["edges_m"]], w["hist"]["counts"]
    lo, hi = 0.7, 3000
    x = lambda cm: L + (W - L - R) * (cm - e[0]) / (e[-1] - e[0])
    y = lambda n: T + (H - T - B) * (math.log10(hi) - math.log10(max(n, lo))) / (math.log10(hi) - math.log10(lo))
    m, s, n = w["residual_median_m"] * 100, w["residual_sd_mad_m"] * 100, w["n_returns"]
    o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f31t f31d">',
         '<title id="f31t">Residuals of LiDAR returns from a plane fitted to a surveyed wall cell</title>',
         f'<desc id="f31d">Histogram of {n:,} residuals in 1 cm bins, count on a logarithmic axis. The peak sits at {m:.1f} cm. '
         f'The dashed curve is a Gaussian with the same median and robust scale ({s:.2f} cm); the histogram has far more '
         f'returns than the curve beyond about 6 cm on either side, and a longer tail on the positive side. Values in the table below.</desc>']
    for k in (1, 10, 100, 1000):
        o.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(k):.1f}" y2="{y(k):.1f}"/><text class="tick" x="{L - 8}" y="{y(k) + 4:.1f}" text-anchor="end">{k:,}</text>')
    o.append(f'<text class="tick" x="{L - 8}" y="{T - 6}" text-anchor="end">returns</text>')
    for t in range(-30, 31, 10):
        o.append(f'<text class="tick" x="{x(t):.1f}" y="{H - B + 18}" text-anchor="middle">{t:+d}</text>'.replace("+0", "0").replace(">-", ">−"))
    o.append(f'<text class="tick" x="{(L + W - R) / 2:.1f}" y="{H - 8}" text-anchor="middle">signed distance from the survey plane (cm), positive towards the quadrangle</text>')
    for a, b, k in zip(e[:-1], e[1:], c):
        if k:
            o.append(f'<rect class="bar s1" x="{x(a) + 1:.1f}" y="{y(k):.1f}" width="{x(b) - x(a) - 2:.1f}" height="{y(lo) - y(k):.1f}"><title>{a:+.0f} to {b:+.0f} cm: {k:,} returns</title></rect>'.replace("+-", "−").replace("-", "−"))
    g = []
    for i in range(601):
        t = e[0] + (e[-1] - e[0]) * i / 600; v = n * 1.0 / (s * math.sqrt(2 * math.pi)) * math.exp(-0.5 * ((t - m) / s) ** 2)
        if v >= lo: g.append(f"{x(t):.1f},{y(v):.1f}")
    o.append(f'<polyline class="ref" points="{" ".join(g)}"/>')
    o.append(f'<line class="ref dotted" x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{T}" y2="{y(lo):.1f}"/>')
    o.append(f'<line class="ref" x1="{W - R + 8}" x2="{W - R + 22}" y1="{y(300):.1f}" y2="{y(300):.1f}"/><text class="lab" x="{W - R + 28}" y="{y(300) + 4:.1f}">Gaussian, same</text><text class="lab" x="{W - R + 28}" y="{y(300) + 18:.1f}">median and MAD</text>')
    o.append(f'<rect class="bar s1" x="{W - R + 8}" y="{y(30) - 6:.1f}" width="14" height="10"/><text class="lab" x="{W - R + 28}" y="{y(30) + 4:.1f}">LiDAR returns</text>')
    o.append(f'<line class="ref dotted" x1="{W - R + 15}" x2="{W - R + 15}" y1="{y(3) - 8:.1f}" y2="{y(3) + 6:.1f}"/><text class="lab" x="{W - R + 28}" y="{y(3) + 4:.1f}">survey plane</text>')
    o.append("</svg>")
    table = ("| Quantity | Value |\n|---|---:|\n"
             f"| returns in the cell | {n:,} |\n| survey points in the cell, plane RMS | {w['cell']['n_survey']}, {w['cell']['survey_rms_m'] * 1e3:.1f} mm |\n"
             f"| median residual | {m:.2f} cm |\n| mean residual | {w['residual_mean_m'] * 100:.2f} cm |\n"
             f"| robust scale, 1.4826 × MAD | {s:.2f} cm |\n| standard deviation | {w['residual_sd_m'] * 100:.2f} cm |\n"
             f"| share beyond 3 robust scales | {w['share_beyond_3mad'] * 100:.1f} % (Gaussian: 0.27 %) |\n"
             f"| share beyond 5 robust scales | {w['share_beyond_5mad'] * 100:.1f} % |\n"
             f"| angle between LiDAR and survey normals, total least squares | {w['tls_angle_to_survey_deg']:.3f}° |\n"
             f"| the same, Huber | {w['huber_angle_to_survey_deg']:.3f}° |\n"
             f"| bound standard deviation of that angle (Gaussian, per axis) | {w['crb_sd_deg'][0]:.3f}°, {w['crb_sd_deg'][1]:.3f}° |").replace("−", "−").replace("| -", "| −")
    return "\n".join(o), table


def sig3(v):
    """Three significant digits; large numbers without an exponent, tiny ones as 1.09 × 10⁻⁶."""
    if 0 < v < 1e-4:
        m, e = f"{v:.2e}".split("e"); return f"{m}\u00a0×\u00a010" + str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{v:.3g}" if v < 1000 else f"{float(f'{v:.3g}'):,.0f}"


def fp32(f):
    """Distance error by origin offset, log error axis; a reference line at the distance being measured."""
    W, H, L, R, T, B = 640, 320, 64, 170, 20, 48
    cols = [("local", f["local"], "local origin"), ("site", f["site"], "site frame, |x| ≈ 120 m"),
            ("1000", f["shifted"]["1000"], "1 km"), ("10000", f["shifted"]["10000"], "10 km"), ("100000", f["shifted"]["100000"], "100 km")]
    xs = [L + (W - L - R) * (i + 0.5) / len(cols) for i in range(len(cols))]
    y = lambda mm: T + (H - T - B) * (5 - math.log10(max(mm, 1e-7))) / 12                # 1e5 mm top, 1e-7 mm bottom
    o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f34t f34d">',
         '<title id="f34t">Error of a float32 point-to-point distance against the distance of the points from the origin</title>',
         '<desc id="f34d">Logarithmic error axis. The direct difference in float32 stays below a micrometre near the origin and grows to 1.8 mm at 100 km. '
         f'The expanded form has a median error of {f["site"]["f32_expand"]["median_m"] * 100:.1f} cm already at the site\'s own coordinates, '
         'a fifth of the distances being measured (dashed line), and a 99th percentile of 45 m at 100 km. Values in the table below.</desc>']
    for k in range(-6, 6, 2):
        o.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(10 ** k):.1f}" y2="{y(10 ** k):.1f}"/><text class="tick" x="{L - 8}" y="{y(10 ** k) + 4:.1f}" text-anchor="end">{pow10(k)}</text>')
    o.append(f'<text class="tick" x="{L - 8}" y="{T - 6}" text-anchor="end">mm</text>')
    for xx, (k, _, name) in zip(xs, cols):
        parts = name.split(", ")
        for j, part in enumerate(parts):
            o.append(f'<text class="tick" x="{xx:.1f}" y="{H - B + 18 + 13 * j}" text-anchor="middle">{part}</text>')
    d = f["distance_median_m"] * 1e3
    o.append(f'<line class="ref" x1="{L}" x2="{W - R}" y1="{y(d):.1f}" y2="{y(d):.1f}"/>')
    ends = [(y(d), "median distance", "ref")]
    for key, stat, cls, name in (("f32_expand", "p99_m", "s2", "expanded, 99th pct"), ("f32_expand", "median_m", "s3", "expanded, median"), ("f32_diff", "median_m", "s1", "direct, median")):
        mm = [c[1][key][stat] * 1e3 for c in cols]
        o.append(f'<polyline class="line {cls}" points="{" ".join(f"{xx:.1f},{y(v):.1f}" for xx, v in zip(xs, mm))}"/>')
        for xx, v, c in zip(xs, mm, cols):
            o.append(f'<circle class="dot {cls}" cx="{xx:.1f}" cy="{y(v):.1f}" r="4.5"><title>{c[2]}, {name}: {sig3(v)} mm</title></circle>')
        ends.append((y(mm[-1]), name, cls))
    ends.sort(); last = -1e9
    for yy, name, cls in ends:
        yy = max(yy, last + 14); last = yy
        mark = f'<line class="{cls if cls == "ref" else "line " + cls}" x1="{W - R + 8}" x2="{W - R + 22}" y1="{yy:.1f}" y2="{yy:.1f}"/>'
        o.append(f'{mark}<text class="lab" x="{W - R + 28}" y="{yy + 4:.1f}">{name}</text>')
    o.append("</svg>")
    mmf = lambda v: sig3(v * 1e3)
    bars = lambda s: s.replace("|x|", r"$\lvert x\rvert$")          # a bare bar would end the table cell
    rows = "\n".join(f"| {bars(c[2])} | {mmf(c[1]['f32_diff']['median_m'])} | {mmf(c[1]['f32_diff']['max_m'])} | {mmf(c[1]['f32_expand']['median_m'])} | "
                     f"{mmf(c[1]['f32_expand']['p99_m'])} | {c[1]['expand_zero_share'] * 100:.0f} % |" for c in cols)
    table = ("| Origin | direct, median (mm) | direct, max (mm) | expanded, median (mm) | expanded, 99th pct (mm) | expanded, computed as 0 |\n"
             "|---|---:|---:|---:|---:|---:|\n" + rows)
    return "\n".join(o), table


def lmtrace(t):
    W, H, L, R, T, B = 640, 300, 56, 150, 20, 46
    gn = [v for v in t["gn"]["cost"] if v == v]; lm = [v for v in t["lm"]["cost"] if v == v]
    n = max(len(gn), len(lm)) - 1
    x = lambda i: L + (W - L - R) * i / n
    y = lambda c: T + (H - T - B) * (9 - math.log10(c)) / 10                         # 1e9 top, 0.1 bottom
    o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f32t f32d">',
         '<title id="f32t">Cost per iteration of Gauss-Newton and Levenberg-Marquardt from a bad start</title>',
         f'<desc id="f32d">Logarithmic cost axis. Gauss-Newton rises from {gn[0]:.2f} to {gn[1]:.2f} at its first step and jumps to {max(gn):.2g} at step {gn.index(max(gn))} '
         f'before settling at {gn[-1]:.4f}. Levenberg-Marquardt never rises and settles at {lm[-1]:.4f}. Both end at the cost of the best plane, '
         'not at the sphere (dotted line, the expected cost at the true sphere).</desc>']
    for k in range(-1, 10, 2):
        o.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(10 ** k):.1f}" y2="{y(10 ** k):.1f}"/><text class="tick" x="{L - 8}" y="{y(10 ** k) + 4:.1f}" text-anchor="end">{pow10(k)}</text>')
    o.append(f'<text class="tick" x="{L}" y="{T - 6}" text-anchor="start">cost</text>')
    for i in range(0, n + 1, 5):
        o.append(f'<text class="tick" x="{x(i):.1f}" y="{H - B + 18}" text-anchor="middle">{i}</text>')
    o.append(f'<text class="tick" x="{(L + W - R) / 2:.1f}" y="{H - 8}" text-anchor="middle">iteration (a rejected Levenberg-Marquardt step repeats the cost)</text>')
    truth = 0.5 * 0.02 ** 2 * 496
    o.append(f'<line class="ref dotted" x1="{L}" x2="{W - R}" y1="{y(truth):.1f}" y2="{y(truth):.1f}"/>')
    ends = [(y(truth), "sphere, expected", "ref dotted")]
    for cs, cls, name in ((gn, "s2", "Gauss-Newton"), (lm, "s1", "Levenberg-Marquardt")):
        o.append(f'<polyline class="line {cls}" points="{" ".join(f"{x(i):.1f},{y(c):.1f}" for i, c in enumerate(cs))}"/>')
        for i, c in enumerate(cs):
            o.append(f'<circle class="dot {cls}" cx="{x(i):.1f}" cy="{y(c):.1f}" r="3.5"><title>{name}, iteration {i}: {c:.6g}</title></circle>')
        ends.append((y(cs[-1]), name, cls))
    ends.sort(); last = -1e9
    for yy, name, cls in ends:
        yy = max(yy, last + 14); last = yy
        mark = f'<line class="{cls if "ref" in cls else "line " + cls}" x1="{W - R + 8}" x2="{W - R + 22}" y1="{yy:.1f}" y2="{yy:.1f}"/>'
        o.append(f'{mark}<text class="lab" x="{W - R + 28}" y="{yy + 4:.1f}">{name}</text>')
    o.append("</svg>")
    return "\n".join(o)


def crb_table(c):
    r = lambda row: f"{row['ratio'][0]:.3f}, {row['ratio'][1]:.3f}"
    rows = [f"| square, 2 cm noise | {row['n']:,} | {row['mean_bound'][0] ** .5 * 180 / math.pi:.4f}° | {r(row)} |" for row in c["C1"]["rows"]]
    for row in c["C2"]["rows"]:
        rows.append(f"| aspect {row['aspect']:g}, 5 mm noise | {row['n']:,} | {min(row['mean_bound']) ** .5 * 180 / math.pi:.4f}°, {max(row['mean_bound']) ** .5 * 180 / math.pi:.4f}° | {r(row)} |")
    b = c.get("breakdown")
    if b:
        rows.append(f"| aspect {b['aspect']:g}, 2 cm noise (breakdown) | {b['n']:,} | {max(b['mean_bound']) ** .5 * 180 / math.pi:.4f}° | {r(b)} |")
    return "| Patch | N | bound SD of the tilt | variance / bound, both tilts |\n|---|---:|---:|---:|\n" + "\n".join(rows)


GRAPH_ALT = ("Four square sparsity plots of 681 by 681 matrices. The first, H in time order, is a thin diagonal with short diagonal streaks off it where loops "
             "close. The second, its Cholesky factor in time order, has large filled triangles below the diagonal. The third, the factor in a random order, is a "
             "scatter of points densest in the bottom-right corner. The fourth, the factor in reverse Cuthill–McKee order, is a thin band along the diagonal.")


def graph(z):
    """Figure 3.5: the nonzeros of H and of its factor in three orders, from graph.npz of labs/ch03/graph.py."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sys.path.insert(0, str(ROOT / "docs/tools")); import figures
    fig, ax = plt.subplots(2, 2, figsize=(6.4, 6.8)); n = int(z["n"])
    for a, (k, title) in zip(ax.ravel(), dict(H="H, time order", time="L, time order", random="L, random order", rcm="L, reverse Cuthill-McKee").items()):
        y, x = z[k].T; a.scatter(x, y, s=0.5, c="#257de0", linewidths=0, edgecolors="none", rasterized=True)
        a.set_xlim(0, n); a.set_ylim(n, 0); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_color("#7a766e")
        a.set_title(f"{title}\n{len(x):,} nonzeros", fontsize=9.5)
        figures.on_phone(a, 1.0)
    return figures.save(fig, ROOT / "docs/assets/ch03/graph", "../assets/ch03/graph", GRAPH_ALT).rstrip()


if __name__ == "__main__":
    run = Path(sys.argv[1]); doc = DOC.read_text()
    rob = json.loads((run / "robust/full/robust.json").read_text())
    svg, tab = hist(rob["wall"]); doc = put(doc, "fig3-1-chart", svg); doc = put(doc, "fig3-1-table", tab)
    svg, tab = fp32(json.loads((run / "fp32/full/fp32.json").read_text())); doc = put(doc, "fig3-4-chart", svg); doc = put(doc, "fig3-4-table", tab)
    doc = put(doc, "fig3-2-chart", lmtrace(json.loads((run / "lm/full/lm.json").read_text())["trace"]))
    doc = put(doc, "crb-table", crb_table(json.loads((run / "crb/full/crb.json").read_text())))
    doc = put(doc, "graph", graph(np.load(run / "graph/graph.npz")))
    DOC.write_text(doc); print("updated", DOC)
