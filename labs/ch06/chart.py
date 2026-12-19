"""Write the Chapter 6 charts (inline SVG) and tables into docs/06-lidar-as-a-measuring-instrument/.

    python labs/ch06/chart.py RUNS_CH06

RUNS_CH06 holds firing/full/firing.json and noise/full/noise.json. Series colours are the validated categorical slots
1-3; each series is labelled at its end and the values are in tables.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("06-lidar-as-a-measuring-instrument")


def rings(f):
    """Two panels over channel 1-64: elevation minus design (deg), and the share of firings with no point."""
    R = f["rings"]; d = [a - b for a, b in zip(R["elev_deg"], R["elev_design_deg"])]; e = R["empty_share_mean"]
    W, L, Rr, T, h, gap = 640, 56, 20, 16, 150, 46
    H = T + 2 * h + gap + 40
    x = lambda n: L + (W - L - Rr) * (n - 0.5) / 64
    y1 = lambda v: T + h * (0.15 - v) / 0.7                                     # +0.15 top, -0.55 bottom
    y2 = lambda v: T + h + gap + h * (1 - v)
    o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f61t f61d">',
         '<title id="f61t">Per channel: measured elevation minus the manual\'s design value, and the share of firings with no point</title>',
         '<desc id="f61d">Top panel: the difference falls smoothly from about minus 0.45 degrees for the bottom channels to near zero '
         'and slightly above for the top channels. Bottom panel: the share of firings without a point is about 11 % for the three '
         'lowest channels, near zero from channel 8 to 22, and rises steadily to about 69 % for the top channel. Values in the table below.</desc>']
    for v in (0.1, 0, -0.1, -0.2, -0.3, -0.4, -0.5):
        o.append(f'<line class="grid" x1="{L}" x2="{W - Rr}" y1="{y1(v):.1f}" y2="{y1(v):.1f}"/><text class="tick" x="{L - 6}" y="{y1(v) + 4:.1f}" text-anchor="end">{v:+.1f}°</text>'.replace("+0.0", "0").replace(">-", ">−"))
    o.append(f'<text class="lab" x="{L}" y="{T - 4}">elevation minus design value</text>')
    for n, v in enumerate(d, 1):
        o.append(f'<circle class="dot s1" cx="{x(n):.1f}" cy="{y1(v):.1f}" r="3.5"><title>channel {n}: {v:+.3f}°</title></circle>')
    for v in (0, 0.25, 0.5, 0.75, 1):
        o.append(f'<line class="grid" x1="{L}" x2="{W - Rr}" y1="{y2(v):.1f}" y2="{y2(v):.1f}"/><text class="tick" x="{L - 6}" y="{y2(v) + 4:.1f}" text-anchor="end">{v * 100:.0f} %</text>')
    o.append(f'<text class="lab" x="{L}" y="{T + h + gap - 6}">firings with no point</text>')
    bw = (W - L - Rr) / 64
    for n, v in enumerate(e, 1):
        o.append(f'<rect class="bar s2" x="{x(n) - bw / 2 + 1:.1f}" y="{y2(v):.1f}" width="{bw - 2:.1f}" height="{y2(0) - y2(v):.1f}"><title>channel {n}: {v * 100:.1f} %</title></rect>')
    for n in (1, 16, 32, 48, 64):
        o.append(f'<text class="tick" x="{x(n):.1f}" y="{y2(0) + 16:.1f}" text-anchor="middle">{n}</text>')
    o.append(f'<text class="tick" x="{(L + W - Rr) / 2:.1f}" y="{H - 4}" text-anchor="middle">channel, 1 at the bottom (−52°) to 64 at the top (+52°)</text>')
    o.append("</svg>")
    rows = "\n".join(f"| {n + 1} | {R['elev_design_deg'][n]:+.3f} | {R['elev_deg'][n]:+.3f} | {d[n]:+.3f} | {R['dt_manual_us'][n]:.2f} | {R['dt_us'][n]:.2f} | {e[n] * 100:.1f} % |"
                     for n in range(64)).replace("| -", "| −").replace("| +", "| ")
    table = ("<details><summary>All 64 channels</summary>\n\n| Channel | design elevation (°) | measured (°) | difference (°) | firing offset, manual (µs) | measured (µs) | firings with no point |\n"
             "|---:|---:|---:|---:|---:|---:|---:|\n" + rows + "\n\n</details>")
    return "\n".join(o), table


def noise(nz):
    """Range noise against incidence, one line per range band."""
    W, L, R, T, B = 640, 52, 110, 18, 44
    H = 300
    x = lambda a: L + (W - L - R) * a / 90
    y = lambda s: T + (H - T - B) * (4 - s) / 4
    bands = [([2, 4], "s1", "2–4 m"), ([4, 6], "s2", "4–6 m"), ([6, 10], "s3", "6–10 m")]
    o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f62t f62d">',
         '<title id="f62t">Range noise of the QT64 on surveyed planar patches against the angle of incidence</title>',
         '<desc id="f62d">Robust standard deviation along the beam, in centimetres, for three range bands. Up to 60 degrees of incidence all values lie '
         'between 1.1 and 1.4 cm, below the manual\'s 2 cm, drawn as a dashed line. Beyond 60 degrees they rise, to between 1.6 and 2.7 cm at 75 to 90 degrees. Values in the table below.</desc>']
    for s in (0, 1, 2, 3, 4):
        o.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(s):.1f}" y2="{y(s):.1f}"/><text class="tick" x="{L - 6}" y="{y(s) + 4:.1f}" text-anchor="end">{s}</text>')
    o.append(f'<text class="tick" x="{L - 6}" y="{T - 6}" text-anchor="end">cm</text>')
    for a in (0, 15, 30, 45, 60, 75, 90):
        o.append(f'<text class="tick" x="{x(a):.1f}" y="{H - B + 16}" text-anchor="middle">{a}°</text>')
    o.append(f'<text class="tick" x="{(L + W - R) / 2:.1f}" y="{H - 6}" text-anchor="middle">angle between the beam and the surface normal</text>')
    o.append(f'<line class="ref" x1="{L}" x2="{W - R}" y1="{y(2):.1f}" y2="{y(2):.1f}"/>')
    ends = [(y(2), "manual, 2 cm", "ref")]
    for rb, cls, name in bands:
        pts = [((t["inc"][0] + t["inc"][1]) / 2, t["sd_range_cm"], t["n"]) for t in nz["table"] if t["r"] == rb]
        if not pts:
            continue
        o.append(f'<polyline class="line {cls}" points="{" ".join(f"{x(a):.1f},{y(min(s, 4)):.1f}" for a, s, _ in pts)}"/>')
        for a, s, n in pts:
            o.append(f'<circle class="dot {cls}" cx="{x(a):.1f}" cy="{y(min(s, 4)):.1f}" r="4"><title>{name}, {a - 7.5:.0f}–{a + 7.5:.0f}°: {s:.2f} cm ({n:,} returns)</title></circle>')
        ends.append((y(min(pts[-1][1], 4)), name, cls))
    ends.sort(); last = -1e9
    for yy, name, cls in ends:
        yy = max(yy, last + 14); last = yy
        mark = f'<line class="{cls if cls == "ref" else "line " + cls}" x1="{W - R + 8}" x2="{W - R + 22}" y1="{yy:.1f}" y2="{yy:.1f}"/>'
        o.append(f'{mark}<text class="lab" x="{W - R + 28}" y="{yy + 4:.1f}">{name}</text>')
    o.append("</svg>")
    rows = "\n".join(f"| {t['r'][0]}–{t['r'][1]} m | {t['inc'][0]}–{t['inc'][1]}° | {t['n']:,} | {t['sd_normal_cm']:.2f} | {t['sd_range_cm']:.2f} | {t['intensity_p50']:.0f} |" for t in nz["table"])
    table = ("| Range | incidence | returns | spread along the normal (cm) | along the beam (cm) | median intensity |\n|---|---|---:|---:|---:|---:|\n" + rows)
    return "\n".join(o), table


def pairs(nz):
    names = ("unlabelled", "planar", "edge", "thin", "vegetated"); p = nz["pairs"]
    sh = lambda v: [c / sum(v) * 100 for c in v]
    a, n, f = sh(p["labels_all"]), sh(p["labels_near"]), sh(p["labels_far"])
    return ("| Survey label under the return | all returns | near echo of a differing pair | far echo |\n|---|---:|---:|---:|\n"
            + "\n".join(f"| {names[i]} | {a[i]:.1f} % | {n[i]:.1f} % | {f[i]:.1f} % |" for i in range(5)))


if __name__ == "__main__":
    run = Path(sys.argv[1]); doc = DOC.read_text()
    f = json.loads((run / "firing/full/firing.json").read_text()); nz = json.loads((run / "noise/full/noise.json").read_text())
    svg, tab = rings(f); doc = put(doc, "fig6-1-chart", svg); doc = put(doc, "fig6-1-table", tab)
    svg, tab = noise(nz); doc = put(doc, "fig6-2-chart", svg); doc = put(doc, "fig6-2-table", tab)
    doc = put(doc, "pairs-table", pairs(nz))
    DOC.write_text(doc); print("updated", DOC)
