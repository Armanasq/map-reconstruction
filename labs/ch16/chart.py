"""Figure 16.1 and the Chapter 16 tables.

    python labs/ch16/chart.py RUNS_DIR

RUNS_DIR holds ch16/surfaces/full/surfaces.json and ch16/diag/diag_points.json. Writes docs/assets/ch16/scores.webp and scores-dark.webp
(left: each surface's precision and recall minus the control's, with 95 % intervals from the paired block bootstrap;
right: the control's precision against the number of sweeps, each voxel counted once and weighted by its returns) and
fills the scores table of docs/16-surfaces-from-points/. Colours: the first two slots of the course's categorical order.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put, themed                                      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("16-surfaces-from-points")
NAMES = dict(points="5 cm voxels (control)", poisson="Poisson", poisson_trim="Poisson, trimmed", bpa="ball pivoting", visibility="visibility")


def figure(s, dg, dst):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for T, out, rc in themed(dst):
        with plt.rc_context(rc):
            _figure(plt, T, s, dg, out)


def _figure(plt, T, s, dg, dst):
    BLUE, ORANGE, INK, MUTED = T["s1"], T["s2"], T["ink2"], T["muted"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150, gridspec_kw=dict(width_ratios=[1.25, 1]))
    meths = ["poisson", "poisson_trim", "bpa", "visibility"]
    for k, m in enumerate(meths):
        r = s[m]
        for off, key, col in ((-0.12, "precision", BLUE), (0.12, "recall", ORANGE)):
            d, se = r[f"{key}_diff"], r[f"{key}_diff_se"]
            a.errorbar(d, k + off, xerr=1.96 * se, fmt="o", ms=6, color=col, mec=T["bg"], mew=1, elinewidth=2, capsize=0,
                       label=key if k == 0 else None)
    a.axvline(0, color=MUTED, lw=1); a.set_yticks(range(len(meths)), [NAMES[m] for m in meths]); a.invert_yaxis()
    a.set_xlabel("difference from the control (share of points within 5 cm)")
    a.legend(frameon=False, loc="upper left"); a.set_title("Surfaces against the points they were built from", fontsize=10, loc="left")
    xs = [dg[e]["sweeps"] for e in ("100", "20", "4", "1")]
    for key, col, lab in (("unweighted", BLUE, "each voxel once"), ("weighted", ORANGE, "weighted by its returns")):
        ys = [dg[e][key] for e in ("100", "20", "4", "1")]
        b.plot(xs, ys, "-o", color=col, lw=2, ms=6, mec=T["bg"], mew=1); b.annotate(lab, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    b.set_xscale("log"); b.set_xlabel("sweeps in the map"); b.set_ylabel("precision at 5 cm"); b.set_ylim(0.5, 0.9); b.set_xlim(50, 20000)
    b.set_title("The control's precision as sweeps are added", fontsize=10, loc="left")
    for ax in (a, b):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="x" if ax is a else "y", color=T["rule"], lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(dst, format="webp", pil_kwargs=dict(quality=85)); plt.close(fig)


def table(s):
    out = "| Surface | samples | precision at 5 cm | recall at 5 cm | precision − control (se) | recall − control (se) |\n|---|---:|---:|---:|---:|---:|\n"
    for m in ("points", "poisson", "poisson_trim", "bpa", "visibility"):
        r = s[m]; dif = lambda k: "" if m == "points" else f"{r[k + '_diff']:+.3f} ({r[k + '_diff_se']:.3f})"
        out += f"| {NAMES[m]} | {r['samples']:,} | {r['precision']:.3f} | {r['recall']:.3f} | {dif('precision')} | {dif('recall')} |\n"
    return out.rstrip("\n")


if __name__ == "__main__":
    runs = Path(sys.argv[1]); d = json.loads((runs / "ch16/surfaces/full/surfaces.json").read_text())
    dg = json.loads((runs / "ch16/diag/diag_points.json").read_text())
    dst = ROOT / "docs/assets/ch16"; dst.mkdir(parents=True, exist_ok=True); figure(d["scores"], dg, dst / "scores.webp")
    doc = DOC.read_text(); doc = put(doc, "scores-table", table(d["scores"])); DOC.write_text(doc); print("updated", DOC)
