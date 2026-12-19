"""Figure 20.1 and the Chapter 20 tables.

    python labs/ch20/chart.py RUNS_DIR

RUNS_DIR holds ch20/obs/full/obs.json and pairs.json. Writes docs/assets/ch20/obs.webp and obs-dark.webp (left: median error over
the fixed footprint against the number of sweeps for the five conditions; right: the same for the real returns and
the four methods) and fills the tables of docs/20-error-against-the-number-of-observations/. Colours: the
course's three validated categorical slots in fixed order, then the secondary and muted inks; every series also has
its own marker shape.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put, themed                                      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("20-error-against-the-number-of-observations")
CONDS = dict(static="1 static", walkers="2 walkers", bias="3 range bias", pose="4 pose error", real="5 real returns")
METHODS = dict(real="baseline (duplicates removed)", every="every return", keyframes="keyframes only", huber="Huber weights",
               countfilter="count filter")
LEVELS = (32, 16, 8, 4, 2, 1)


def figure(c, dst):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for T, out, rc in themed(dst):
        with plt.rc_context(rc):
            _figure(plt, T, c, out)


def _series(ax, T, c, names, cols):
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator, ScalarFormatter
    for (n, lab), col, mk in zip(names.items(), cols, "osD^v"):           # marker shape as a second encoding
        cv = c["curves_footprint"][n]; x = c["sweeps"][n]; y = cv["medians_mm"]
        pts = [(a, b) for a, b in zip(x, y) if a and b == b]
        ls = "--" if n == "walkers" else "-"                                # walkers coincide with static: dashed on top
        ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, marker=mk, color=col, lw=2, ms=4, mec=T["bg"], mew=1,
                label=f"{lab} (slope {cv['slope']:+.2f})".replace("-", "−"))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("sweeps fused")
    ax.xaxis.set_major_locator(FixedLocator([50, 100, 200, 500, 1000, 2000, 5000])); ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20])); ax.yaxis.set_minor_locator(NullLocator())
    for a in (ax.xaxis, ax.yaxis):
        f = ScalarFormatter(); f.set_scientific(False); a.set_major_formatter(f); a.set_minor_formatter(NullFormatter())
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(color=T["rule"], lw=0.8); ax.set_axisbelow(True)


def _figure(plt, T, c, dst):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150, sharey=True)
    _series(a, T, c, CONDS, [T["s1"], T["s2"], T["s3"], T["ink2"], T["muted"]])
    a.set_ylabel("median |error| over the fixed footprint (mm)"); a.legend(frameon=False, fontsize=8, loc="lower left")
    a.set_title("Five conditions", fontsize=10, loc="left")
    _series(b, T, c, METHODS, [T["muted"], T["s1"], T["s2"], T["s3"], T["ink2"]])
    b.legend(frameon=False, fontsize=8, loc="lower left"); b.set_title("Real returns: simple explanations as methods", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(dst, format="webp", pil_kwargs=dict(quality=85)); plt.close(fig)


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
    runs = Path(sys.argv[1]); c = json.loads((runs / "ch20/obs/full/obs.json").read_text())
    dst = ROOT / "docs/assets/ch20"; dst.mkdir(parents=True, exist_ok=True); figure(c, dst / "obs.webp")
    doc = DOC.read_text()
    p = json.loads((runs / "ch20/obs/full/pairs.json").read_text())
    for name, body in (("conditions-table", curves(c, CONDS)), ("methods-table", curves(c, METHODS)), ("pairs-table", pairs(p)),
                       ("attribution-table", attribution(c))):
        doc = put(doc, name, body)
    DOC.write_text(doc); print("updated", DOC)
