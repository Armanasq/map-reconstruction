"""Write the Chapter 2 lab chart (inline SVG + table) into docs/02-tools-and-environment/.

    python labs/ch02/chart.py SPHERE_JSON

SPHERE_JSON is full/sphere.json from labs.ch02.sphere. Log-log axes: voxel size against median radial error.
Series colours are validated categorical slots 1-3 (light and dark). Orange and aqua are below 3:1 on the light
paper, so every series carries a direct label and the values are in the table.
"""
import json, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from labs.ch01.chart import put                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("02-tools-and-environment")


def chart(rows):
    W, H, L, R, T, B = 640, 330, 56, 178, 20, 48
    x = lambda v: L + (W - L - R) * (math.log10(v) - math.log10(1.6)) / (math.log10(25) - math.log10(1.6))
    y = lambda mm: T + (H - T - B) * (2 - math.log10(mm)) / 4                    # 100 mm at the top, 0.01 mm at the bottom
    vs = [r["v"] * 100 for r in rows]
    series = (("mesh", "s1", "Chapter 1 TSDF"), ("shifted", "s2", "moved half a voxel"), ("floor", "s3", "exact distances"))
    o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f21t f21d">',
         '<title id="f21t">Median radial error of the sphere mesh against voxel size</title>',
         '<desc id="f21d">Log-log chart over voxel sizes 2, 5, 10 and 20 cm. The Chapter 1 TSDF rises from '
         f'{rows[0]["mesh"]["median_abs_m"] * 1e3:.2f} to {rows[-1]["mesh"]["median_abs_m"] * 1e3:.1f} mm and crosses the v/10 limit between 5 and 10 cm. '
         'Meshing exact distances stays below the v squared over 8R line. The mesh moved by half a voxel sits near 0.43 v. Values in the table below.</desc>']
    for e in range(-2, 3):
        o.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(10 ** e):.1f}" y2="{y(10 ** e):.1f}"/>'
                 f'<text class="tick" x="{L - 8}" y="{y(10 ** e) + 4:.1f}" text-anchor="end">{10 ** e:g}</text>')
    o.append(f'<text class="tick" x="{L - 8}" y="{T - 6}" text-anchor="end">mm</text>')
    for v in vs:
        o.append(f'<text class="tick" x="{x(v):.1f}" y="{H - B + 18}" text-anchor="middle">{v:g}</text>')
    o.append(f'<text class="tick" x="{(L + W - R) / 2:.1f}" y="{H - 8}" text-anchor="middle">voxel size v (cm)</text>')
    ends = []
    for f, cls, name in (("lim", "ref", "limit v/10 (S2)"), ("pred", "ref dotted", "v²/(8R)")):
        g = (lambda v: v) if f == "lim" else (lambda v: v * v / 80)                # v/10 in mm = v in cm; v^2/(8R), R = 1 m
        o.append(f'<line class="{cls}" x1="{x(1.8):.1f}" x2="{x(22):.1f}" y1="{y(g(1.8)):.1f}" y2="{y(g(22)):.1f}"/>')
        ends.append((y(g(22)), name, cls))
    for key, cls, name in series:
        mm = [r[key]["median_abs_m"] * 1e3 for r in rows]
        o.append(f'<polyline class="line {cls}" points="{" ".join(f"{x(v):.1f},{y(m):.1f}" for v, m in zip(vs, mm))}"/>')
        for v, m in zip(vs, mm):
            o.append(f'<circle class="dot {cls}" cx="{x(v):.1f}" cy="{y(m):.1f}" r="4.5"><title>v = {v:g} cm, {name}: {m:.3g} mm</title></circle>')
        ends.append((y(mm[-1]), name, cls))
    ends.sort(); last = -1e9
    for yy, name, cls in ends:                                                     # direct labels, nudged apart
        yy = max(yy, last + 14); last = yy
        mark = f'<line class="{cls if "ref" in cls else "line " + cls}" x1="{W - R + 8}" x2="{W - R + 22}" y1="{yy:.1f}" y2="{yy:.1f}"/>'
        o.append(f'{mark}<text class="lab" x="{W - R + 28}" y="{yy + 4:.1f}">{name}</text>')
    o.append("</svg>")
    rows_md = "\n".join(
        f'| {r["v"] * 100:g} | {r["mesh"]["fit_err_m"] * 1e3:.2f} | {r["mesh"]["median_abs_m"] * 1e3:.2f} | {r["mesh"]["mean_m"] * 1e3:+.2f} | '
        f'{r["mesh"]["p99_abs_m"] * 1e3:.1f} | {r["floor"]["median_abs_m"] * 1e3:.3f} | {r["shifted"]["median_abs_m"] * 1e3:.1f} | '
        f'{"pass" if r["S2"] else "**fail**"} |'.replace("+-", "−").replace("-", "−") for r in rows)
    table = ("| v (cm) | fit error (mm) | median \\|e\\| (mm) | mean e (mm) | 99th pct \\|e\\| (mm) | exact distances, median (mm) | moved half a voxel, median (mm) | S2 |\n"
             "|---:|---:|---:|---:|---:|---:|---:|---|\n" + rows_md)
    return "\n".join(o), table


def mechanism(theta_deg=65.0, k=0.42, a_deg=-12.0, phone=False):
    """Figure 2.2: one ray meeting a circle of radius 1 at incidence theta. The samples k in front of and k behind the
    hit carry the same projective value |k| but lie at different true distances (drawn exactly, k exaggerated).
    A phone has no room for the sentences beside the samples: there these are A and B, and the sentences stand below."""
    import numpy as np
    W, H, s, ox, oy = (350, 276, 250.0, 243.0, 322.0) if phone else (640, 262, 250.0, 300.0, 312.0)
    end, kind = ("-p", "chart on-phone") if phone else ("", "chart on-wide")
    P = lambda q: (ox + s * q[0], oy - s * q[1])
    a, th = np.radians(a_deg), np.radians(theta_deg)
    n = np.array([np.sin(a), np.cos(a)]); t = np.array([np.cos(a), -np.sin(a)]); hit = n
    u = -np.cos(th) * n + np.sin(th) * t                                     # ray direction, into the surface
    xf, xb = hit - k * u, hit + k * u
    sf, sb = xf / np.linalg.norm(xf), xb / np.linalg.norm(xb)                # nearest surface points
    df, db = np.linalg.norm(xf) - 1, 1 - np.linalg.norm(xb)
    arc = " ".join("{:.1f},{:.1f}".format(*P((np.sin(b), np.cos(b)))) for b in np.radians(np.linspace(-62, 62, 90)) if ox + s * np.sin(b) < W - 2)
    o = [f'<svg class="{kind}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f22t{end} f22d{end}">',
         f'<title id="f22t{end}">Projective distance on a curved surface</title>',
         f'<desc id="f22d{end}">A ray meets a circle at {theta_deg:.0f} degrees from the normal. Two samples sit the same distance k along the ray, '
         f'one before the hit and one after. The one in front is {df / (k * np.cos(th)):.2f} times k cos theta from the surface, the one behind '
         f'{db / (k * np.cos(th)):.2f} times. Drawn to scale with k = {k} R.</desc>',
         f'<polyline class="line s3" points="{arc}"/>']
    tl, tr = P(hit - 0.55 * t), P(hit + 0.55 * t)
    o.append(f'<line class="ref" x1="{tl[0]:.1f}" y1="{tl[1]:.1f}" x2="{tr[0]:.1f}" y2="{tr[1]:.1f}"/>')
    r0, r1 = P(hit - 0.75 * u), P(hit + 0.62 * u)
    o.append(f'<line class="line s1" x1="{r0[0]:.1f}" y1="{r0[1]:.1f}" x2="{r1[0]:.1f}" y2="{r1[1]:.1f}"/>')
    for x, sx, cls in ((xf, sf, "s2"), (xb, sb, "s2")):
        a0, a1 = P(x), P(sx)
        o.append(f'<line class="line {cls}" x1="{a0[0]:.1f}" y1="{a0[1]:.1f}" x2="{a1[0]:.1f}" y2="{a1[1]:.1f}"/>')
    for q, cls in ((xf, "s1"), (xb, "s1"), (hit, "s3")):
        c = P(q); o.append(f'<circle class="dot {cls}" cx="{c[0]:.1f}" cy="{c[1]:.1f}" r="5"/>')
    lab = lambda q, dx, dy, txt, anchor="start": o.append(f'<text class="lab" x="{P(q)[0] + dx:.1f}" y="{P(q)[1] + dy:.1f}" text-anchor="{anchor}">{txt}</text>')
    if phone:
        lab(xf, 8, -7, "A"); lab(xb, 8, 17, "B"); lab(hit, 8, -10, "hit")
        lab(hit + 0.55 * t, 21, -11, "tangent plane", "end"); lab(hit - 0.75 * u, -6, -14, f"ray, {theta_deg:.0f}° from the normal")
        lab(np.array([np.sin(np.radians(-58)), np.cos(np.radians(-58))]), 10, 14, "surface, radius R")
        for y, line in ((234, f"A, k before the hit: {df / k:.3f} k from the surface"), (252, f"B, k after the hit: {db / k:.3f} k from the surface"),
                        (270, f"A and B from the tangent plane: {np.cos(th):.3f} k")):
            o.append(f'<text class="lab" x="4" y="{y}">{line}</text>')
        return "\n".join(o + ["</svg>"])
    lab(xf, 10, -16, f"in front, k before the hit: {df / k:.3f} k from the surface")
    lab(xb, 4, 34, f"behind, k after the hit: {db / k:.3f} k", "end")
    lab(hit, 10, -12, "hit")
    lab(hit + 0.55 * t, 7, 4, f"tangent plane: both {np.cos(th):.3f} k")
    lab(np.array([np.sin(np.radians(-58)), np.cos(np.radians(-58))]), 10, 14, "surface, radius R")
    lab(hit - 0.75 * u, -6, -14, f"ray, {theta_deg:.0f}° from the normal")
    o.append("</svg>")
    return "\n".join(o) + "\n" + mechanism(theta_deg, k, a_deg, phone=True)


if __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1]).read_text())["rows"]
    svg, table = chart(rows); doc = DOC.read_text()
    doc = put(doc, "fig2-1-chart", svg); doc = put(doc, "fig2-1-table", table); doc = put(doc, "fig2-2", mechanism())
    DOC.write_text(doc); print("updated", DOC)
