"""Figure 17.1 and the Chapter 17 table.

    python labs/ch17/chart.py RUNS_DIR

RUNS_DIR holds ch17/baseline/full/baseline.json and ch17/diag/diag_incidence.json. Writes docs/assets/ch17/carve.webp
and carve-dark.webp (left: share of control points carving removes, by incidence angle, on the smoke sweeps; right:
precision, recall and the recall of each survey class for three filters that remove the same number of points, each
minus the control, 95 % intervals from the paired block bootstrap) and fills the tables of
docs/17-occupancy-and-free-space/. Colours: categorical slots 1 to 3 in the course's order.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put, themed                                      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("17-occupancy-and-free-space")
BINS = (("0_45", "0–45°"), ("45_60", "45–60°"), ("60_75", "60–75°"), ("75_90", "75–90°"))


def figure(c, dg, dst):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for T, out, rc in themed(dst):
        with plt.rc_context(rc):
            _figure(plt, T, c, dg, out)


def _figure(plt, T, c, dg, dst):
    BLUE, ORANGE, INK, MUTED = T["s1"], T["s2"], T["ink2"], T["muted"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), dpi=150, gridspec_kw=dict(width_ratios=[1, 1.2]))
    x = range(len(BINS)); y = [dg[f"removal_share_{k}"] for k, _ in BINS]
    a.bar(x, y, width=0.6, color=BLUE)
    for i, v in zip(x, y):
        a.annotate(f"{v:.2f}", (i, v), xytext=(0, 3), textcoords="offset points", ha="center", color=INK, fontsize=9)
    a.set_xticks(list(x), [lab for _, lab in BINS]); a.set_xlabel("angle between the surface normal and the beam")
    a.set_ylabel("share of points removed"); a.set_ylim(0, 0.6)
    a.set_title("Carving removes surfaces seen at a shallow angle (60 sweeps)", fontsize=10, loc="left")
    ARMS = (("carved", "carving", BLUE), ("count", "fewest returns", ORANGE), ("random", "at random", T["s3"]))
    rows = [("precision", None), ("recall", None)] + [(f"recall, {k}", k) for k in ("thin", "vegetated", "planar", "edge")]
    for j, (arm, lab, col) in enumerate(ARMS):
        for k, (name, cls) in enumerate(rows):
            if cls is None:
                q = c["pairs"][f"{arm}-points"]; d, se = q[name], q[name + "_se"]
            else:
                v = c["classes"][arm][cls]; d, se = v["diff"], v["diff_se"]
            b.errorbar(d, k + (j - 1) * 0.22, xerr=1.96 * se, fmt="o", ms=5, color=col, mec=T["bg"], mew=1, elinewidth=2,
                       label=lab if k == 0 else None)
    b.axvline(0, color=MUTED, lw=1); b.set_yticks(range(len(rows)), [r[0] for r in rows]); b.invert_yaxis()
    b.set_xlabel("filtered minus the control (share within 5 cm)")
    b.legend(frameon=False, loc="lower left", title="11.2 million points removed by", title_fontsize=9, fontsize=9, alignment="left")
    b.set_title("The whole walk: three filters, same number of points", fontsize=10, loc="left")
    for ax in (a, b):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y" if ax is a else "x", color=T["rule"], lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(dst, format="webp", pil_kwargs=dict(quality=85)); plt.close(fig)


def table(c):
    s, pr = c["scores"], c["pairs"]
    out = "| Map | points | precision at 5 cm | recall at 5 cm | precision − control (se) | recall − control (se) |\n|---|---:|---:|---:|---:|---:|\n"
    out += f"| 5 cm voxels (control) | {s['points']['samples']:,} | {s['points']['precision']:.4f} | {s['points']['recall']:.4f} | | |\n"
    for arm, lab in (("carved", "carved"), ("count", "fewest returns removed"), ("random", "removed at random")):
        q = pr[f"{arm}-points"]
        out += (f"| {lab} | {s[arm]['samples']:,} | {s[arm]['precision']:.4f} | {s[arm]['recall']:.4f} | "
                f"{q['precision']:+.4f} ({q['precision_se']:.4f}) | {q['recall']:+.4f} ({q['recall_se']:.4f}) |\n")
    q = pr["carved-count"]
    out += f"| carved − fewest returns | | | | {q['precision']:+.4f} ({q['precision_se']:.4f}) | {q['recall']:+.4f} ({q['recall_se']:.4f}) |\n\n"
    out += "| Survey class | survey points | recall of the control | carved − control (se) | fewest returns − control (se) | random − control (se) |\n|---|---:|---:|---:|---:|---:|\n"
    for k, v in c["classes"]["carved"].items():
        out += f"| {k} | {v['points']:,} | {v['control']:.4f} | " + " | ".join(
            f"{c['classes'][a][k]['diff']:+.4f} ({c['classes'][a][k]['diff_se']:.4f})" for a in ("carved", "count", "random")) + " |\n"
    return out.rstrip("\n")


if __name__ == "__main__":
    runs = Path(sys.argv[1]); c = json.loads((runs / "ch17/baseline/full/baseline.json").read_text())
    dg = json.loads((runs / "ch17/diag/diag_incidence.json").read_text())
    dst = ROOT / "docs/assets/ch17"; dst.mkdir(parents=True, exist_ok=True); figure(c, dg, dst / "carve.webp")
    DOC.write_text(put(DOC.read_text(), "carve-table", table(c))); print("updated", DOC)
