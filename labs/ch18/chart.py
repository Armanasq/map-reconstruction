"""Figure 18.1 and the Chapter 18 table.

    python labs/ch18/chart.py RUNS_DIR

RUNS_DIR holds ch18/fusion/full/fusion.json. Writes docs/assets/ch18/fusion.webp and fusion-dark.webp (left: median
error of the mesh on the two known-answer surfaces, sphere and plane, for each distance, with the criteria; right:
precision and recall of each fused mesh minus the control, and proj minus euclid, 95 % intervals from the paired block
bootstrap) and fills the table of docs/18-truncated-signed-distance-fusion/. Colours: categorical slots 1 and 2 in
the course's order.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put, themed                                      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("18-truncated-signed-distance-fusion")
KINDS = (("euclid", "straight-line distance"), ("proj", "projective distance"))


def figure(c, dst):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for T, out, rc in themed(dst):
        with plt.rc_context(rc):
            _figure(plt, T, c, out)


def _figure(plt, T, c, dst):
    COL, INK, MUTED = {"euclid": T["s1"], "proj": T["s2"]}, T["ink2"], T["muted"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), dpi=150, gridspec_kw=dict(width_ratios=[1, 1.2]))
    tests = (("sphere, R = 1 m (T1)", c["T1"], 5.0), ("plane, 1 cm noise (T2)", c["plane"], 2.0))
    for i, (_, res, lim) in enumerate(tests):
        for j, (k, lab) in enumerate(KINDS):
            v = res[k]["median_abs_mm"]; x = i + (j - 0.5) * 0.32
            a.bar(x, v, width=0.3, color=COL[k], label=lab if i == 0 else None)
            a.annotate(f"{v:.2f}", (x, v), xytext=(0, 3), textcoords="offset points", ha="center", color=INK, fontsize=9)
        a.hlines(lim, i - 0.4, i + 0.4, color=INK, lw=1.2, linestyles="--")
        a.annotate(f"criterion {lim:g} mm", (i + 0.4, lim), xytext=(0, 3), textcoords="offset points", ha="right", color=INK, fontsize=8)
    a.set_xticks([0, 1], [t[0] for t in tests]); a.set_ylabel("median |error| of mesh vertices (mm)"); a.set_ylim(0, 6)
    a.legend(frameon=False, loc="upper left", fontsize=9)
    a.set_title("Known answers at 5 cm voxels", fontsize=10, loc="left")
    rows = (("euclid-points", "straight-line − control"), ("proj-points", "projective − control"), ("proj-euclid", "projective − straight-line"))
    for j, (m, col) in enumerate((("precision", T["s1"]), ("recall", T["s2"]))):
        for k, (pair, _) in enumerate(rows):
            q = c["pairs"][pair]
            b.errorbar(q[m], k + (j - 0.5) * 0.25, xerr=1.96 * q[m + "_se"], fmt="o", ms=5, color=col, mec=T["bg"], mew=1,
                       elinewidth=2, label=m if k == 0 else None)
    b.axvline(0, color=MUTED, lw=1); b.set_yticks(range(len(rows)), [r[1] for r in rows]); b.invert_yaxis()
    b.set_xlabel("difference in the share within 5 cm")
    b.legend(frameon=False, loc="lower left", fontsize=9)
    b.set_title("The whole walk: fused meshes against the 5 cm voxel means", fontsize=10, loc="left")
    for ax in (a, b):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y" if ax is a else "x", color=T["rule"], lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(dst, format="webp", pil_kwargs=dict(quality=85)); plt.close(fig)


def table(c):
    s, pr, vx, tr = c["scores"], c["pairs"], c["voxels"], c["triangles"]
    out = "| Map | voxels | triangles | samples | precision at 5 cm | recall at 5 cm | precision − control (se) | recall − control (se) |\n"
    out += "|---|---:|---:|---:|---:|---:|---:|---:|\n"
    out += f"| 5 cm voxel means (control) | | | {s['points']['samples']:,} | {s['points']['precision']:.4f} | {s['points']['recall']:.4f} | | |\n"
    for k, lab in KINDS:
        q = pr[f"{k}-points"]
        out += (f"| fused, {lab} | {vx[k]:,} | {tr[k]:,} | {s[k]['samples']:,} | {s[k]['precision']:.4f} | {s[k]['recall']:.4f} | "
                f"{q['precision']:+.4f} ({q['precision_se']:.4f}) | {q['recall']:+.4f} ({q['recall_se']:.4f}) |\n")
    q = pr["proj-euclid"]
    out += f"| projective − straight-line | | | | | | {q['precision']:+.4f} ({q['precision_se']:.4f}) | {q['recall']:+.4f} ({q['recall_se']:.4f}) |"
    return out


if __name__ == "__main__":
    runs = Path(sys.argv[1]); c = json.loads((runs / "ch18/fusion/full/fusion.json").read_text())
    dst = ROOT / "docs/assets/ch18"; dst.mkdir(parents=True, exist_ok=True); figure(c, dst / "fusion.webp")
    DOC.write_text(put(DOC.read_text(), "fusion-table", table(c))); print("updated", DOC)
