"""Figure 20.1 and the Chapter 20 tables.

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
METHODS = dict(real="baseline (duplicates removed)", every="every return", keyframes="keyframes only", huber="Huber weights",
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


def curves(c, names):
    out = ("| Condition or method | sweeps at k = 1 | median error, k = 32 to 1 (mm) | slope (se) | area (mm) | "
           "subsets at k = 8 (mm) | slope, all vertices (se) | precision, recall at k = 1 |\n|---|---:|---|---:|---:|---|---:|---|\n")
    for n, lab in names.items():
        f, a = c["curves_footprint"][n], c["curves"][n]
        med = ", ".join("–" if m != m else f"{m:.1f}" for m in f["medians_mm"])
        sub = ", ".join(f"{m:.1f}" for m in f.get("subset_mm", []))
        out += (f"| {lab} | {c['sweeps'][n][-1]:,} | {med} | {f['slope']:+.3f} ({f['slope_se']:.3f}) | {f['area_mm']:.1f} | {sub} | "
                f"{a['slope']:+.3f} ({a['slope_se']:.3f}) | {a['precision'][-1]:.3f}, {a['recall'][-1]:.3f} |\n")
    return out.rstrip("\n")


PAIRS = {"every - real": "every return − baseline", "keyframes - real": "keyframes only − baseline", "huber - real": "Huber weights − baseline",
         "countfilter - real": "count filter − baseline", "walkers - static": "2 walkers − 1 static", "bias - static": "3 range bias − 1 static",
         "pose - static": "4 pose error − 1 static"}


def pairs(p):
    out = "| Comparison at every sweep | precision difference (se) | recall difference (se) |\n|---|---:|---:|\n"
    for k, lab in PAIRS.items():
        v = p["pairs"][k]; out += f"| {lab} | {v['precision']['diff']:+.4f} ({v['precision']['se']:.4f}) | {v['recall']['diff']:+.4f} ({v['recall']['se']:.4f}) |\n"
    return out.rstrip("\n")


def attribution(c):
    a = c["attribution"]; n = a["sampled"]; out = "| Cause | returns | share |\n|---|---:|---:|\n"
    for k in ("second surface", "range bias", "mixed pixel", "foreground", "unsurveyed"):
        v = a["causes"].get(k, 0); out += f"| {k} | {v:,} | {100 * v / n:.1f} % |\n"
    return out + f"| all sampled | {n:,} | 100 % |"


if __name__ == "__main__":
    if sys.argv[1] == "--figure":
        print(figures.save(figure(json.loads((Path(sys.argv[2]) / "obs/full/obs.json").read_text())), sys.argv[3])); sys.exit()
    runs = Path(sys.argv[1]); c = json.loads((runs / "ch20/obs/full/obs.json").read_text())
    dst = ROOT / "docs/assets/ch20"; dst.mkdir(parents=True, exist_ok=True); figures.save(figure(c), dst / "slopes")
    doc = DOC.read_text()
    p = json.loads((runs / "ch20/obs/full/pairs.json").read_text())
    for name, body in (("conditions-table", curves(c, CONDS)), ("methods-table", curves(c, METHODS)), ("pairs-table", pairs(p)),
                       ("attribution-table", attribution(c))):
        doc = put(doc, name, body)
    DOC.write_text(doc); print("updated", DOC)
