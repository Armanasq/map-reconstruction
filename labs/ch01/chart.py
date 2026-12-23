"""Write the Figure 1.5 chart (inline SVG + table) and the colour keys of Figures 1.2 and 1.5 into Chapter 1.

    python labs/ch01/chart.py SWEEP_JSON

SWEEP_JSON is fig/sweep.json from fig_data.py (sweep). The output replaces the text between
<!-- generated:NAME --> and <!-- /generated:NAME --> in docs/01-what-3d-map-reconstruction-is/.
Series colours are validated categorical slots 1 and 2 (light and dark). The light orange is below 3:1 on the paper,
so every series carries a direct label and the values are in the table.
"""
import json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("01-what-3d-map-reconstruction-is")
SEQ_BLUE = ["#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
NO_SURVEY = "#bdbab3"

# Raster figures are written twice, for the site's light and dark schemes (docs use #only-light and #only-dark).
# Surfaces and inks are the site's; series colours are categorical slots 1 and 2 as validated for each surface.
THEMES = {
    "light": dict(bg="#fcfbf8", ink="#1b1a18", ink2="#4a4741", muted="#7a766e", rule="#e4e0d8", s1="#257de0", s2="#f47230", s3="#00b894",
                  seq=SEQ_BLUE[::2], low="#f4f8fd"),
    "dark": dict(bg="#151413", ink="#e7e2d8", ink2="#bdb7ab", muted="#8d887e", rule="#2c2a27", s1="#338ced", s2="#e76624", s3="#00a888",
                 seq=["#1b64be", "#2370cd", "#257de0", "#519ced", "#84b9f3", "#9dc8f7"], low="#1d1c1a"),
}


def themed(dst):
    """(theme, path, matplotlib rc) for each scheme: dst itself for light, dst with a -dark suffix for dark."""
    dst = Path(dst)
    for name, T in THEMES.items():
        rc = {"figure.facecolor": T["bg"], "axes.facecolor": T["bg"], "savefig.facecolor": T["bg"], "text.color": T["ink2"],
              "axes.labelcolor": T["ink2"], "axes.edgecolor": T["muted"], "xtick.color": T["muted"], "ytick.color": T["muted"],
              "xtick.labelcolor": T["ink2"], "ytick.labelcolor": T["ink2"], "legend.labelcolor": T["ink2"]}
        yield T, (dst if name == "light" else dst.with_name(dst.stem + "-dark" + dst.suffix)), rc


def chart(c):
    W, H, L, R, T, B = 640, 300, 52, 150, 28, 44
    xs = [L + (W - L - R) * (i + 0.5) / len(c["bands"]) for i in range(len(c["bands"]))]
    top = 2 * int(max(c["single_cm"] + c["deskew_cm"]) / 2 + 1)
    y = lambda v: T + (H - T - B) * (1 - v / top)
    o = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="f13t f13d">',
         '<title id="f13t">Median distance to the survey by range band</title>',
         '<desc id="f13d">Two lines over five range bands. With a pose per return the median stays between '
         f'{min(c["deskew_cm"]):.1f} and {max(c["deskew_cm"]):.1f} cm. With one pose per sweep it rises from '
         f'{c["single_cm"][0]:.1f} to {c["single_cm"][-1]:.1f} cm. Values in the table below.</desc>']
    for v in range(0, top + 1, 2):
        o.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text class="tick" x="{L - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{v}</text>')
    o.append(f'<text class="tick" x="{L - 8}" y="{T - 12}" text-anchor="end">cm</text>')
    for x, b in zip(xs, c["bands"]):
        o.append(f'<text class="tick" x="{x:.1f}" y="{H - B + 20}" text-anchor="middle">{b.replace("-", "–")} m</text>')
    o.append(f'<text class="tick" x="{(L + W - R) / 2:.1f}" y="{H - 6}" text-anchor="middle">range from the sensor</text>')
    for key, cls, name in (("single_cm", "s2", "one pose per sweep"), ("deskew_cm", "s1", "pose per return")):
        pts = " ".join(f"{x:.1f},{y(v):.1f}" for x, v in zip(xs, c[key]))
        o.append(f'<polyline class="line {cls}" points="{pts}"/>')
        for x, v, b, n in zip(xs, c[key], c["bands"], c["n"]):
            o.append(f'<circle class="dot {cls}" cx="{x:.1f}" cy="{y(v):.1f}" r="4.5"><title>{b.replace("-", "–")} m, {name}: {v:.2f} cm (n = {n:,})</title></circle>')
        ly = y(c[key][-1])
        o.append(f'<line class="line {cls}" x1="{xs[-1] + 12:.1f}" x2="{xs[-1] + 26:.1f}" y1="{ly:.1f}" y2="{ly:.1f}"/><text class="lab" x="{xs[-1] + 32:.1f}" y="{ly + 4:.1f}">{name}</text>')
    o.append("</svg>")
    rows = "\n".join(f'| {b.replace("-", "–")} m | {n:,} | {s:.2f} | {d:.2f} |' for b, n, s, d in zip(c["bands"], c["n"], c["single_cm"], c["deskew_cm"]))
    table = f"| Range | Returns | One pose per sweep (cm) | Pose per return (cm) |\n|---|---:|---:|---:|\n{rows}"
    return "\n".join(o), table


def ramp_key():
    stops = "".join(f'<stop offset="{i / (len(SEQ_BLUE) - 1):.3f}" stop-color="{h}"/>' for i, h in enumerate(SEQ_BLUE))
    ticks = "".join(f'<line class="grid" x1="{20 + 300 * v / 20:.1f}" x2="{20 + 300 * v / 20:.1f}" y1="30" y2="34"/><text class="tick" x="{20 + 300 * v / 20:.1f}" y="47" text-anchor="middle">{v}{"+" * (v == 20)}</text>' for v in range(0, 21, 5))
    return (f'<svg class="key" viewBox="0 0 560 56" role="img" aria-label="Colour key: distance to the survey, light blue 0 cm to dark blue 20 cm or more; grey, no survey point within 2 m.">'
            f'<defs><linearGradient id="seqk">{stops}</linearGradient></defs><rect x="20" y="16" width="300" height="12" fill="url(#seqk)"/>{ticks}'
            f'<text class="tick" x="330" y="26">cm to the survey</text>'
            f'<rect x="440" y="16" width="12" height="12" fill="{NO_SURVEY}"/><text class="tick" x="458" y="26">none within 2 m</text></svg>')


def div_key():
    return ('<svg class="key" viewBox="0 0 560 56" role="img" aria-label="Colour key: signed distance from red, 15 cm behind a surface, through light grey at the surface, to blue, 15 cm in front; flat pale grey, not observed; dark line, the zero level set.">'
            '<defs><linearGradient id="divk"><stop offset="0" stop-color="#ec4647"/><stop offset=".5" stop-color="#efefef"/><stop offset="1" stop-color="#2370cd"/></linearGradient></defs>'
            '<rect x="20" y="16" width="300" height="12" fill="url(#divk)"/>'
            + "".join(f'<line class="grid" x1="{20 + 300 * (v + 15) / 30:.1f}" x2="{20 + 300 * (v + 15) / 30:.1f}" y1="30" y2="34"/><text class="tick" x="{20 + 300 * (v + 15) / 30:.1f}" y="47" text-anchor="middle">{v:+d}</text>' for v in (-15, 0, 15)).replace("+0", "0").replace(">-", ">\u2212")
            + '<text class="tick" x="330" y="26">cm, behind / in front</text>'
            '<rect x="440" y="16" width="12" height="12" fill="#e4e4e4"/><text class="tick" x="458" y="26">not observed</text></svg>')


def put(doc, name, body):
    pat = re.compile(rf"(<!-- generated:{name} -->\n).*?(<!-- /generated:{name} -->)", re.S)
    if not pat.search(doc):
        print("no markers for", name); return doc
    return pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), doc)


if __name__ == "__main__":
    c = json.loads(Path(sys.argv[1]).read_text())["chart"]
    svg, table = chart(c); doc = DOC.read_text()
    doc = put(doc, "fig1-3-chart", svg); doc = put(doc, "fig1-3-table", table)
    doc = put(doc, "fig1-3-key", ramp_key()); doc = put(doc, "fig1-2-key", div_key())
    DOC.write_text(doc); print("updated", DOC)
