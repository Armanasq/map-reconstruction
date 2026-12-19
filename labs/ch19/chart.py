"""Figure 19.1 and the Chapter 19 tables.

    python labs/ch19/chart.py RUNS_DIR

RUNS_DIR holds ch19/vdb/full/vdb.json. Writes docs/assets/ch19/vdb.webp and vdb-dark.webp (left: precision and recall
of each VDBFusion mesh minus the control, 95 % intervals from the paired block bootstrap; right: recall by structure
class for the control and three meshes) and fills the tables of docs/19-vdbfusion-on-spires/. Colours: categorical
slots 1 to 3 in the course's order, and the muted ink for the control.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put, themed                                      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("19-vdbfusion-on-spires")
INPUT = dict(every="every return", dedup="duplicates removed", first="first return only")
NAMES = {f"vdb{v}_{k}": f"{v} cm, {lab}" for v in (5, 10) for k, lab in INPUT.items()}
NAMES["vdb5_dedup_w0"] = "5 cm, duplicates removed, minimum weight 0, no hole filling"
SHORT = {k: v.replace(", minimum weight 0, no hole filling", ", weight 0") for k, v in NAMES.items()}
CLASSES = ("planar", "edge", "vegetated", "thin")


def figure(c, dst):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for T, out, rc in themed(dst):
        with plt.rc_context(rc):
            _figure(plt, T, c, out)


def _figure(plt, T, c, dst):
    INK, MUTED = T["ink2"], T["muted"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150, gridspec_kw=dict(width_ratios=[1.15, 1]))
    rows = list(NAMES)
    for j, (m, col) in enumerate((("precision", T["s1"]), ("recall", T["s2"]))):
        for k, n in enumerate(rows):
            q = c["pairs"][f"{n}-points"]
            a.errorbar(q[m], k + (j - 0.5) * 0.3, xerr=1.96 * q[m + "_se"], fmt="o", ms=5, color=col, mec=T["bg"], mew=1,
                       elinewidth=2, label=m if k == 0 else None)
    a.axvline(0, color=MUTED, lw=1); a.set_yticks(range(len(rows)), [SHORT[n] for n in rows]); a.invert_yaxis()
    a.set_xlabel("mesh minus the 5 cm voxel means, share within 5 cm"); a.legend(frameon=False, loc="lower right", fontsize=9)
    a.set_title("The whole walk: each mesh against the control", fontsize=10, loc="left")
    series = (("points", "5 cm voxel means (control)", MUTED), ("vdb5_dedup", SHORT["vdb5_dedup"], T["s1"]),
              ("vdb10_dedup", SHORT["vdb10_dedup"], T["s2"]), ("vdb5_dedup_w0", SHORT["vdb5_dedup_w0"], T["s3"]))
    w = 0.2
    for i, (n, lab, col) in enumerate(series):
        v = [c["classes"][k]["control"] if n == "points" else c["classes"][k][n]["recall"] for k in CLASSES]
        b.bar([x + (i - 1.5) * w for x in range(len(CLASSES))], v, width=w - 0.02, color=col, label=lab)
    b.set_xticks(range(len(CLASSES)), [f"{k}\n{cnt(c['classes'][k]['points'])}" for k in CLASSES]); b.set_ylim(0, 1.18)
    b.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    b.set_ylabel("recall at 5 cm"); b.set_xlabel("class and survey points near the path"); b.legend(frameon=False, loc="upper center", ncol=2, fontsize=8)
    b.set_title("Recall by structure class (Chapter 5's labels)", fontsize=10, loc="left")
    for ax in (a, b):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="x" if ax is a else "y", color=T["rule"], lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(dst, format="webp", pil_kwargs=dict(quality=85)); plt.close(fig)


def cnt(n):
    return f"{n / 1e6:.2f} M" if n >= 1e5 else f"{n / 1e3:.0f} k"


def f(q, m):
    return f"{q[m]:+.4f} ({q[m + '_se']:.4f})"


def scores(c):
    s, pr, rt = c["scores"], c["pairs"], c["runtime"]
    out = "| Map | triangles | samples | precision at 5 cm | recall at 5 cm | precision − control (se) | recall − control (se) |\n"
    out += "|---|---:|---:|---:|---:|---:|---:|\n"
    out += f"| 5 cm voxel means (control) | | {s['points']['samples']:,} | {s['points']['precision']:.4f} | {s['points']['recall']:.4f} | | |\n"
    for n, lab in NAMES.items():
        q = pr[f"{n}-points"]
        out += f"| {lab} | {rt[n]['triangles']:,} | {s[n]['samples']:,} | {s[n]['precision']:.4f} | {s[n]['recall']:.4f} | {f(q, 'precision')} | {f(q, 'recall')} |\n"
    return out.rstrip("\n")


def pairs(c):
    pr = c["pairs"]; out = "| Comparison | precision difference (se) | recall difference (se) |\n|---|---:|---:|\n"
    for v in (5, 10):
        for k in ("every", "first"):
            out += f"| {v} cm: {INPUT[k]} − duplicates removed | {f(pr[f'vdb{v}_{k}-vdb{v}_dedup'], 'precision')} | {f(pr[f'vdb{v}_{k}-vdb{v}_dedup'], 'recall')} |\n"
    out += f"| duplicates removed: 10 cm − 5 cm | {f(pr['vdb10_dedup-vdb5_dedup'], 'precision')} | {f(pr['vdb10_dedup-vdb5_dedup'], 'recall')} |\n"
    out += f"| 5 cm, duplicates removed: stated rule − weight 0 without hole filling | {f(pr['vdb5_dedup-vdb5_dedup_w0'], 'precision')} | {f(pr['vdb5_dedup-vdb5_dedup_w0'], 'recall')} |"
    return out


def classes(c):
    C = c["classes"]; out = "| Map | " + " | ".join(f"{k} ({C[k]['points']:,})" for k in CLASSES) + " |\n|---|" + "---:|" * len(CLASSES) + "\n"
    out += "| 5 cm voxel means (control) | " + " | ".join(f"{C[k]['control']:.3f}" for k in CLASSES) + " |\n"
    for n, lab in NAMES.items():
        out += f"| {lab} | " + " | ".join(f"{C[k][n]['recall']:.3f} ({C[k][n]['diff']:+.3f})" for k in CLASSES) + " |\n"
    return out.rstrip("\n")


def runtime(c):
    rt = c["runtime"]; out = ("| Setting | returns per sweep (median) | seconds per sweep: median | 95th percentile | largest | "
                              "integration (min) | extraction (s) | peak memory (GB) |\n|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for n, lab in NAMES.items():
        r = rt[n]
        out += (f"| {lab} | {r['points_per_sweep_median']:,.0f} | {r['sweep_s_median']:.3f} | {r['sweep_s_p95']:.3f} | {r['sweep_s_max']:.3f} | "
                f"{r['integrate_s'] / 60:.1f} | {r['extract_s']:.1f} | {r['peak_gb']:.2f} |\n")
    return out.rstrip("\n")


if __name__ == "__main__":
    runs = Path(sys.argv[1]); c = json.loads((runs / "ch19/vdb/full/vdb.json").read_text())
    dst = ROOT / "docs/assets/ch19"; dst.mkdir(parents=True, exist_ok=True); figure(c, dst / "vdb.webp")
    doc = DOC.read_text()
    for name, fn in (("vdb-table", scores), ("pairs-table", pairs), ("class-table", classes), ("runtime-table", runtime)):
        doc = put(doc, name, fn(c))
    DOC.write_text(doc); print("updated", DOC)
