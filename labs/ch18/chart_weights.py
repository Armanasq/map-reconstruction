"""The two figures of weights and slant and the tables of the Chapter 18 lab page, from labs.ch18.weights.

    python labs/ch18/chart_weights.py REPORT.json STEM       # STEM-filter and STEM-slant, each .webp, -dark, -narrow, -narrow-dark; prints the HTML and the tables

STEM-filter: precision against recall as the least number of returns grows, for the 5 cm voxel means and the fused meshes, with
95 % intervals of the paired difference from the voxel means at three recalls. STEM-slant: recall by the best slant under which
a survey point was seen, over bars for the share of the lost survey points in each class."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs/tools"))
import figures                                                               # noqa: E402

SHOW = (("points", "voxel means", "#1f6fc9", "o"), ("equal", "mesh, equal weights", "#d1551a", "s"),
        ("fade", "mesh, fading", "#0a8f73", "D"), ("band", "mesh, band along normal", "#6a4ce2", "^"))
ALT = dict(
    filter=("Precision against recall as the least number of returns grows, for the voxel means, the fused mesh with equal weights, the fused mesh with "
            "fading behind the surface and the one with a band along the normal. The voxel means start at precision 0.56 and recall 0.93, the mesh with "
            "equal weights at 0.63 and 0.86. Between recalls of 0.8 and 0.5 the two curves nearly coincide, the curve with fading lies above both, and "
            "the band lies far below."),
    slant=("Recall by the smallest slant at which a survey point was seen, over the share of the lost points. Up to 45 degrees the voxel means recall "
           "0.99 and the equal weights 0.90, and 88 percent of the lost points are in this class. Beyond 80 degrees every map recalls about half or less."))


def style(plt):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#d9d9d6"})


def key(ax, where):
    """The key stays in the empty corner of the plot on a phone too, where the tool would put it underneath and take its height from the plot."""
    ax.legend(loc=where, fontsize=8.6, handlelength=1.4, handletextpad=.6, borderpad=.3, borderaxespad=.3)._below = True


def by_count(plt, c):
    fig, a = plt.subplots(figsize=(6.4, 5.2)); L = c["least"]
    for m, label, col, mark in SHOW:
        q = c["curves"][m]; p, r = (np.array([np.nan if x is None else x for x in q[k]], float) for k in ("precision", "recall")); ok = r > 0.02
        a.plot(r[ok], p[ok], marker=mark, ms=5, mec="w", mew=.6, color=col, label=label, lw=1.6)
        a.annotate("1", (r[0], p[0]), xytext=(0, -6), textcoords="offset points", color=col, ha="center", va="top")
        for k in (3, 50) if m == "points" else ():                       # beside their own curve: the others lie on its lower left
            i = L.index(k); at = dict(xytext=(0, 6), ha="center", va="bottom") if k == 50 else dict(xytext=(7, 0), ha="left", va="center")
            a.annotate(str(k), (r[i], p[i]), textcoords="offset points", color=col, **at)
    for k in ("0.00", "0.10", "0.30"):
        e = c["at_equal_recall"][k]
        if e["equal"]["se"] and np.isfinite(e["equal"]["precision"]):
            a.errorbar(e["recall"], e["equal"]["precision"], yerr=1.96 * e["equal"]["se"], color="#d1551a", capsize=3, lw=1.4)
    a.set_xlim(0, 1); a.set_ylim(.35, 1.07); a.set_xlabel("recall at 5 cm"); a.set_ylabel("precision at 5 cm"); key(a, "lower left")
    return fig


def by_slant(plt, c):
    fig, b = plt.subplots(figsize=(6.4, 5.2)); rows = c["by_slant"]; x = np.arange(len(rows)); share = [r["share_of_lost"] for r in rows]
    b.bar(x, share, color="#c9c9c4", width=0.8)
    for i in range(3):
        b.annotate(f"{100 * share[i]:.0f} %", (i, .5 if i == 0 else share[i]), xytext=(0, 3), textcoords="offset points", ha="center")
    b.annotate("of the lost points", (.5, .5), xytext=(4, 3), textcoords="offset points")
    for m, label, col, mark in SHOW:
        b.plot(x, [r[m] for r in rows], marker=mark, ms=5, mec="w", mew=.6, color=col, lw=1.6, label=label)
    edges = [r["slant"][0] for r in rows] + [rows[-1]["slant"][1]]
    b.set_xticks(np.arange(len(edges)) - .5, edges); b.set_xlim(-.5, len(rows) - .5); b.set_ylim(0, 1.02); b.set_ylabel("recall, share of the lost points")
    b.set_xlabel("smallest slant a point was seen at (°)"); key(b, "lower right"); b.grid(False, axis="x")
    return fig


NAMES = dict(equal="equal weights", cos=r"$\cos\theta$", cos2=r"$\cos^2\theta$", fade="equal, fading from 5 cm", cos2fade=r"$\cos^2\theta$, fading from 5 cm", band="band and distance along the normal")


def tables(c):
    p = c["curves"]["points"]; true = lambda s: s.replace("-", "−"); f = lambda d, k: true(f"{d[k]:+.4f} ({d[k + '_se']:.4f})")
    print("| Fused mesh | precision<br>− voxel means (se) | recall<br>− voxel means (se) |\n|---|---:|---:|")
    print(f"| voxel means, 5 cm | {p['precision'][0]:.4f} | {p['recall'][0]:.4f} |")
    for m, n in NAMES.items():
        q, d = c["curves"][m], c["at_m1"][f"{m}-points"]; print(f"| {n} | {q['precision'][0]:.4f}<br>{f(d, 'precision')} | {q['recall'][0]:.4f}<br>{f(d, 'recall')} |")
    print("\n| Pair | precision (se) | recall (se) |\n|---|---:|---:|")
    for k, d in c["at_m1"].items():
        if not k.endswith("-points"):
            print(f"| {k} | {f(d, 'precision')} | {f(d, 'recall')} |")
    print("\n| Fused mesh, nothing removed | its recall | its precision | voxel means at that recall | difference (se) |\n|---|---:|---:|---:|---:|")
    for m, e in c.get("at_own_recall", {}).items():
        print(f"| {NAMES[m]} | {e['recall']:.3f} | {e['precision']:.3f} | {e['points']:.3f} | {e['minus_points']:+.3f} ({e['se']:.3f}) |")
    print("\n| Recall | voxel means | equal weights<br>− voxel means (se) | fading<br>− voxel means (se) |\n|---:|---:|---:|---:|")
    g = lambda e: f"{e['precision']:.3f}<br>" + true(f"{e['minus_points']:+.3f} ({e['se']:.3f})") + ("" if e["draws"] > .99 else f" [{e['draws']:.0%} of draws]") if e else ""
    for r, e in {**{f"{v['recall']:.3f}": dict(v, points=v["points"]["precision"]) for v in c["at_equal_recall"].values()}, **c.get("at_fixed_recall", {})}.items():
        print(f"| {r} | {e['points']:.3f} | " + " | ".join(g({"draws": 1, **e[m]} if m in e else None) for m in ("equal", "fade")) + " |")
    print("\n| Smallest slant | share of the survey | median returns | voxel means | equal weights | band along the normal | share of the lost points |\n|---|---:|---:|---:|---:|---:|---:|")
    for r in c["by_slant"]:
        print(f"| {r['slant'][0]} to {r['slant'][1]}° | {r['share_of_survey']:.1%} | {r['median_returns']:.0f} | {r['points']:.3f} | {r['equal']:.3f} | {r['band']:.3f} | {r['share_of_lost']:.1%} |")
    print("\n| Returns near the point | share of the survey | voxel means | equal weights | band | share of the lost points |\n|---|---:|---:|---:|---:|---:|")
    for r in c["by_returns"]:
        print(f"| {r['returns'][0]} to {r['returns'][1] - 1} | {r['share_of_survey']:.1%} | {r['points']:.3f} | {r['equal']:.3f} | {r['band']:.3f} | {r['share_of_lost']:.1%} |")


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = json.loads(Path(sys.argv[1]).read_text())
    stem = Path(sys.argv[2]); style(plt)
    for name, draw in (("filter", by_count), ("slant", by_slant)):
        print(figures.save(draw(plt, c), f"{stem}-{name}", f"../assets/ch18/{stem.name}-{name}", ALT[name]))
    tables(c)
