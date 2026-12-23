"""Write the Chapter 9 chart (inline SVG) and tables into docs/09-calibration-and-time-synchronisation/.

    python labs/ch09/chart.py RUNS_CH09

RUNS_CH09 holds project/full/project.json and diag_p2/diag_p2.json. The time scan of the three cameras in the
validated categorical slots 1-3, each labelled at its end; the curves are also in a table.
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("09-calibration-and-time-synchronisation")
MINUS = lambda s: re.sub(r"(?<![\w\"-])-(?=\d)", "\u2212", s)            # a true minus sign in text and tables, not in coordinates
NAME = {"cam0": "front (cam0)", "cam1": "left (cam1)", "cam2": "right (cam2)"}


def timescan(d):
    g = [t * 1000 for t in d["grid_dt_s"]]; cams = d["cameras"]
    lo = min(min(v["t"]["curve"]) for v in cams.values()); hi = max(max(v["t"]["curve"]) for v in cams.values())
    lo, hi = float(int(lo * 2)) / 2, float(int(hi * 2) + 1) / 2
    W, L, R, T, B, H = 640, 56, 130, 18, 44, 300
    x = lambda t: L + (W - L - R) * (t + 60) / 120
    y = lambda v: T + (H - T - B) * (hi - v) / (hi - lo)
    o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f92t f92d">',
         '<title id="f92t">Edge distance against a shift of the image timestamps</title>',
         '<desc id="f92d">' + " ".join(f"{NAME[c]}: {min(v['t']['curve']):.2f} px at {v['t']['best'] * 1000:+.0f} ms, "
                                      f"{v['t']['curve'][0]:.2f} px at -60 ms and {v['t']['curve'][-1]:.2f} px at +60 ms." for c, v in cams.items())
         + ' Values in the table below.</desc>']; o[-1] = MINUS(o[-1])
    step = 0.5 if hi - lo <= 4 else 1.0; v = lo
    while v <= hi + 1e-9:
        o.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text class="tick" x="{L - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:g}</text>')
        v += step
    for t in (-60, -40, -20, 0, 20, 40, 60):
        o.append(f'<text class="tick" x="{x(t):.1f}" y="{H - B + 16}" text-anchor="middle">{t:+d} ms</text>'.replace("+0 ms", "0").replace(">-", ">\u2212"))
    o.append(f'<text class="tick" x="{(L + W - R) / 2:.1f}" y="{H - 6}" text-anchor="middle">shift of the image timestamp</text>')
    o.append(f'<text class="tick" x="{L}" y="{T - 6}">px</text>')
    ends = []
    for (c, v), cls in zip(cams.items(), ("s1", "s2", "s3")):
        cv = v["t"]["curve"]
        o.append(f'<polyline class="line {cls}" points="{" ".join(f"{x(t):.1f},{y(s):.1f}" for t, s in zip(g, cv))}"/>')
        for t, s in zip(g, cv):
            if round(t) % 10 == 0:
                o.append(f'<circle class="dot {cls}" cx="{x(t):.1f}" cy="{y(s):.1f}" r="4"><title>{NAME[c]}, {MINUS(f"{t:+.0f}")} ms: {s:.2f} px</title></circle>')
        ends.append((y(cv[-1]), NAME[c], cls))
    ends.sort(); last = -1e9
    for yy, name, cls in ends:
        yy = max(yy, last + 14); last = yy
        o.append(f'<line class="line {cls}" x1="{W - R + 8}" x2="{W - R + 22}" y1="{yy:.1f}" y2="{yy:.1f}"/><text class="lab" x="{W - R + 28}" y="{yy + 4:.1f}">{name}</text>')
    o.append("</svg>")
    rows = [i for i, t in enumerate(g) if round(t) % 20 == 0 or abs(t) <= 4.1]
    table = ("| Shift | " + " | ".join(NAME[c] for c in cams) + " |\n|---:|" + "---:|" * len(cams) + "\n"
             + "\n".join(f"| {g[i]:+.0f} ms | " + " | ".join(f"{v['t']['curve'][i]:.2f} px" for v in cams.values()) + " |" for i in rows))
    return "\n".join(o), MINUS(table.replace("| +0 ms |", "| 0 |"))


CI = lambda r: MINUS(f"{r['best']:+.2f}° [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]")
AX = (("x", "x, pitch"), ("y", "y, yaw"), ("z", "z, roll"))


def minima(d, p2):
    out = "| Camera | axis | all returns | nearer than 6 m | 6 m and beyond |\n|---|---|---:|---:|---:|\n"
    for c, v in d["cameras"].items():
        for a, nm in AX:
            out += f"| {NAME[c]} | {nm} | {CI(v[a])} | {CI(p2[c]['near'][a])} | {CI(p2[c]['far'][a])} |\n"
    return out.rstrip("\n")


def colmap(p2, pc):
    out = "| Camera | axis | Kalibr, 6 m and beyond | COLMAP, nearer than 6 m | COLMAP, 6 m and beyond |\n|---|---|---:|---:|---:|\n"
    for c in NAME:
        for a, nm in AX:
            out += f"| {NAME[c]} | {nm} | {CI(p2[c]['far'][a])} | {CI(pc[c]['near'][a])} | {CI(pc[c]['far'][a])} |\n"
    return out.rstrip("\n")


def scores(d):
    out = "| Camera | score (px) | local baseline (px) | below it | image mean (px) | returns |\n|---|---:|---:|---:|---:|---:|\n"          # what the text compares comes first
    for c, v in d["cameras"].items():
        p = v["P0"]
        out += (f"| {NAME[c]} | {p['score_px']:.2f} | {p['local_null_px']:.2f} | {p['below_local_null']} of {v['images_used']} "
                f"| {p['random_px']:.2f} | {v['edge_returns_in_image_median']:.0f} |\n")
    return out.rstrip("\n")


if __name__ == "__main__":
    r = Path(sys.argv[1]); d = json.loads((r / "project/full/project.json").read_text()); p2 = json.loads((r / "diag_p2/diag_p2.json").read_text())
    pc = json.loads((r / "diag_p2/diag_p2_colmap.json").read_text())
    doc = DOC.read_text(); svg, tab = timescan(d)
    doc = put(doc, "fig9-2-chart", svg); doc = put(doc, "fig9-2-table", tab); doc = put(doc, "minima-table", minima(d, p2)); doc = put(doc, "score-table", scores(d)); doc = put(doc, "colmap-table", colmap(p2, pc))
    DOC.write_text(doc); print("updated", DOC)
