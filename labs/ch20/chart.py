"""The figure of the five curves and the tables of Chapter 20.

    python labs/ch20/chart.py RUNS_DIR
    python labs/ch20/chart.py --figure RECORDS STEM      only the figure, from results/ch20 say, to STEM.webp and its variants

RUNS_DIR holds ch20/obs/full/obs.json and pairs.json. Writes docs/assets/ch20/slopes.webp (and -dark, -narrow, -narrow-dark;
docs/tools/figures.py) and fills the tables of docs/20-error-against-the-number-of-observations/. Left, median error over the
fixed footprint against the number of sweeps for the five conditions; right, the four methods minus the baseline, because on
the axis of the left panel four of its five lines fall on each other. One hue per condition, every line named at its end.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put                                              # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
sys.path.insert(0, str(ROOT / "docs/tools"))
import figures  # noqa: E402
DOC = ChapterDoc("20-error-against-the-number-of-observations")
CONDS = dict(static="1 static", walkers="2 walkers", bias="3 range bias", pose="4 pose error", real="5 real returns")
METHODS = dict(real="baseline", every="every return", keyframes="keyframes only", huber="Huber weights",
               countfilter="count filter")
LEVELS = (32, 16, 8, 4, 2, 1)


# hue of a condition, from the four that stay apart for colour-blind readers on both grounds; walkers and static are one line
HUE = dict(real="#1f6fc9", bias="#d1551a", pose="#6a4ce2", static="#0a8f73")
METHOD_HUE = dict(huber="#d1551a", every="#6a4ce2", countfilter="#0a8f73", keyframes="#161616")


def figure(c):
    """Left, error against sweeps, named and with its slope at the end of each line. Right, methods minus the baseline."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
    minus = lambda t: t.replace("-", "\u2212")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#d9d9d6",
                         "axes.titlelocation": "left", "axes.titlesize": 10})
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 4.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
    cv = c["curves_footprint"]
    if cv["walkers"]["medians_mm"] != cv["static"]["medians_mm"]:
        raise ValueError("static and walkers no longer coincide: draw both")
    for n, name, mk in (("real", "real returns", "o"), ("bias", "range bias", "s"), ("pose", "pose error", "D"),
                        ("static", "static, the same\nwith walkers", "^")):
        a.plot(c["sweeps"][n], cv[n]["medians_mm"], marker=mk, ms=5, mec="w", mew=.8, lw=2, color=HUE[n], label=minus(f"{name} {cv[n]['slope']:+.2f}"))
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("sweeps fused"); a.set_ylabel("median error (mm)"); a.set_title("Five conditions, slope at the end")
    a.xaxis.set_major_locator(FixedLocator([200, 500, 1000, 2000, 5000])); a.yaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20]))
    for ax in (a.xaxis, a.yaxis):
        ax.set_minor_locator(NullLocator()); ax.set_minor_formatter(NullFormatter()); ax.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    base = cv["real"]["medians_mm"]; k = range(len(LEVELS))
    b.plot(k, [0] * len(LEVELS), color=HUE["real"], lw=2, label="baseline")
    for n, name, mk in (("huber", "Huber weights", "v"), ("every", "every return", "s"), ("countfilter", "count filter", "^"),
                        ("keyframes", "keyframes only", "D")):
        b.plot(k, [m - r for m, r in zip(cv[n]["medians_mm"], base)], marker=mk, ms=5, mec="w", mew=.8, lw=2, color=METHOD_HUE[n], label=name)
    b.set_xticks(list(k), ["1/32", "1/16", "1/8", "1/4", "1/2", "all"]); b.set_xlabel("share of the sweeps"); b.set_ylabel("median error minus baseline (mm)")
    b.set_title("Real returns, four methods"); b.set_ylim(-4, 1)
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: minus(f"{v:+.0f}") if v else "0"))
    figures.label_ends(a); figures.label_ends(b)
    return fig


def medians(c, names, what):
    """One column per level. Seven narrow columns are what a phone shows without scrolling, so slopes and scores have tables of their own."""
    out = f"| {what} | " + " | ".join(map(str, LEVELS)) + " |\n|---|" + "---:|" * len(LEVELS) + "\n"
    for n, lab in names.items():
        out += f"| {lab.replace('keyframes', 'key&shy;frames')} | " + " | ".join("–" if m != m else f"{m:.1f}" for m in c["curves_footprint"][n]["medians_mm"]) + " |\n"
    return out + "\n: Median error in mm over the fixed footprint, when every $k$-th sweep is fused, for $k$ = 32 to 1"


def slopes(c, names, what):
    out = f"| {what} | slope (se) | every vertex (se) | area (mm) | sets 2 and 3 (mm) |\n|---|---:|---:|---:|---:|\n"
    for n, lab in names.items():
        f, a = c["curves_footprint"][n], c["curves"][n]; two = ", ".join(f"{m:.1f}" for m in f["subset_mm"][1:])
        out += f"| {lab} | {f['slope']:+.3f} ({f['slope_se']:.3f}) | {a['slope']:+.3f} ({a['slope_se']:.3f}) | {f['area_mm']:.1f} | {two} |\n"
    return out + "\n: Slope over the fixed footprint and over every vertex, area, and median error of the other two sets at $k = 8$"


def scores(c, names, what):
    out = f"| {what} | sweeps | precision | recall |\n|---|---:|---:|---:|\n"
    for n, lab in names.items():
        a = c["curves"][n]; out += f"| {lab} | {c['sweeps'][n][-1]:,} | {a['precision'][-1]:.3f} | {a['recall'][-1]:.3f} |\n"
    return out + "\n: Precision and recall at 5 cm with all sweeps, $k = 1$"


PAIRS = {"every - real": "every return − baseline", "keyframes - real": "keyframes only − baseline", "huber - real": "Huber weights − baseline",
         "countfilter - real": "count filter − baseline"}
PAIRS_SIMULATED = {"walkers - static": "2 walkers − 1 static", "bias - static": "3 range bias − 1 static", "pose - static": "4 pose error − 1 static"}


def pairs(p, names, what):
    signed = lambda v: f"{v:+.4f}" if abs(v) >= .00005 else "0.0000"
    out = f"| {what} | precision, difference (se) | recall, difference (se) |\n|---|---:|---:|\n"
    for k, lab in names.items():
        v = p["pairs"][k]; out += f"| {lab} | {signed(v['precision']['diff'])} ({v['precision']['se']:.4f}) | {signed(v['recall']['diff'])} ({v['recall']['se']:.4f}) |\n"
    return out + "\n: Differences between two maps of all sweeps, with standard errors from the paired block bootstrap"


def attribution(c):
    a = c["attribution"]; n = a["sampled"]; out = "| Cause | returns | share |\n|---|---:|---:|\n"
    for k in ("second surface", "range bias", "mixed pixel", "foreground", "unsurveyed"):
        v = a["causes"].get(k, 0); out += f"| {k} | {v:,} | {100 * v / n:.1f} % |\n"
    return out + f"| all sampled | {n:,} | 100 % |"


def tables(c, p):
    """{name of the markers: table}"""
    return {f"{group}-{f.__name__}": f(d, names, what) for group, names, sim, what in (("conditions", CONDS, PAIRS_SIMULATED, "Condition"), ("methods", METHODS, PAIRS, "Method"))
            for f, d, names in ((medians, c, names), (slopes, c, names), (scores, c, names), (pairs, p, sim))}


if __name__ == "__main__":
    if sys.argv[1] == "--figure":
        print(figures.save(figure(json.loads((Path(sys.argv[2]) / "obs/full/obs.json").read_text())), sys.argv[3])); sys.exit()
    runs = Path(sys.argv[1]); c = json.loads((runs / "ch20/obs/full/obs.json").read_text())
    dst = ROOT / "docs/assets/ch20"; dst.mkdir(parents=True, exist_ok=True); figures.save(figure(c), dst / "slopes")
    doc = DOC.read_text()
    p = json.loads((runs / "ch20/obs/full/pairs.json").read_text())
    for name, body in (*tables(c, p).items(), ("attribution-table", attribution(c))):
        doc = put(doc, name, body)
    DOC.write_text(doc); print("updated", DOC)
