"""The figure of the whole walk in Section 19.3 and the Chapter 19 tables.

    python labs/ch19/chart.py RUNS_DIR

RUNS_DIR holds ch19/vdb/full/vdb.json (or give results/ and its folder ch19). Writes docs/assets/ch19/settings.webp with its dark and phone
versions (first panel: precision and recall of each VDBFusion mesh minus the control, 95 % intervals from the paired block bootstrap; second
panel: recall by structure class for the control and three meshes), prints the HTML that shows it, and fills the tables of
docs/19-vdbfusion-on-spires/.
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs/tools"))
import figures                                                               # noqa: E402
from labs.ch01.chart import put                                              # noqa: E402
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("19-vdbfusion-on-spires")
INPUT = dict(every="every return", dedup="duplicates removed", first="first return only")
NAMES = {f"vdb{v}_{k}": f"{v} cm, {lab}" for v in (5, 10) for k, lab in INPUT.items()}
NAMES["vdb5_dedup_w0"] = "5 cm, duplicates removed, minimum weight 0, no hole filling"
SHORT = {k: v.replace(", minimum weight 0, no hole filling", ", weight 0") for k, v in NAMES.items()}
ROWS = {n: t.replace("5 cm, duplicates removed, weight", "5 cm, duplicates\nremoved, weight") if n.endswith("w0") else t.replace(", ", ",\n", 1) for n, t in SHORT.items()}
CLASSES = ("planar", "edge", "vegetated", "thin")


ALT = ("Two panels. In the first, precision and recall of seven VDBFusion meshes minus those of the 5 cm voxel means: precision gains from +0.06 to +0.30 "
       "and recall losses from −0.06 to −0.15, all with narrow intervals. In the second, recall by structure class: planar and edge surfaces keep most of "
       "their recall, vegetation falls from 0.83 to between 0.31 and 0.46, and thin structures from 0.58 to between 0.20 and 0.44.")


def figure(plt, c):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#d9d9d6", "axes.axisbelow": True})
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 4.6), gridspec_kw=dict(width_ratios=[1.1, 1])); rows = list(NAMES)
    blue, orange, green = "#1f6fc9", "#d1551a", "#0a8f73"
    for m, mark in (("precision", "o"), ("recall", "D")):
        for k, n in enumerate(rows):
            q = c["pairs"][f"{n}-points"]; col = green if n.endswith("w0") else orange if n.startswith("vdb10") else blue
            a.errorbar(q[m], k, xerr=1.96 * q[m + "_se"], fmt=mark, ms=5, color=col, elinewidth=2)
    a.text(-0.1, -0.75, "recall", ha="center"); a.text(0.2, -0.75, "precision", ha="center"); a.set_ylim(len(rows) - 0.5, -1.1)
    a.axvline(0, color="#8a8780", lw=1); a.set_yticks(range(len(rows)), [ROWS[n] for n in rows]); a.set_xlim(-0.2, 0.35)
    a.set_xlabel("difference in share within 5 cm"); a.grid(False, axis="y"); a.set_title("Each mesh minus the voxel means", loc="left", fontsize=10)
    series = (("points", "voxel means", "#8a8780"), ("vdb5_dedup", "mesh, 5 cm", blue), ("vdb10_dedup", "mesh, 10 cm", orange),
              ("vdb5_dedup_w0", "5 cm, weight 0", green))
    w = 0.2
    for i, (n, lab, col) in enumerate(series):
        v = [c["classes"][k]["control"] if n == "points" else c["classes"][k][n]["recall"] for k in CLASSES]
        b.bar([x + (i - 1.5) * w for x in range(len(CLASSES))], v, width=w - 0.02, color=col, label=lab)
    b.set_xticks(range(len(CLASSES)), CLASSES); b.set_ylim(0, 1.3); b.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1]); b.set_ylabel("recall at 5 cm"); b.grid(False, axis="x")
    b.legend(frameon=False, loc="upper right", handlelength=1.2); b.set_title("Recall by structure class", loc="left", fontsize=10); figures.on_phone(a, 1.25); figures.on_phone(b, 1.0)
    return fig


def minus(t):
    """A hyphen before a digit is set as a minus sign."""
    return re.sub(r"-(?=\d)", "−", t)


def f(q, m):
    return minus(f"{q[m]:+.4f} ({q[m + '_se']:.4f})")


def scores(c):
    s, pr = c["scores"], c["pairs"]
    out = "| Map | precision | recall | precision − control (se) | recall − control (se) |\n|---|---:|---:|---:|---:|\n"
    out += f"| 5 cm voxel means (control) | {s['points']['precision']:.4f} | {s['points']['recall']:.4f} | | |\n"
    for n, lab in SHORT.items():
        q = pr[f"{n}-points"]; out += f"| {lab} | {s[n]['precision']:.4f} | {s[n]['recall']:.4f} | {f(q, 'precision')} | {f(q, 'recall')} |\n"
    return out.rstrip("\n")


def sizes(c):
    s = c["scores"]; out = f"| Map | triangles | samples |\n|---|---:|---:|\n| 5 cm voxel means (control) | | {s['points']['samples']:,} |\n"
    return (out + "".join(f"| {lab} | {c['runtime'][n]['triangles']:,} | {s[n]['samples']:,} |\n" for n, lab in SHORT.items())).rstrip("\n")


def pairs(c):
    pr = c["pairs"]; out = "| Comparison | precision difference (se) | recall difference (se) |\n|---|---:|---:|\n"
    for v in (5, 10):
        for k in ("every", "first"):
            out += f"| {v} cm: {INPUT[k]} − duplicates removed | {f(pr[f'vdb{v}_{k}-vdb{v}_dedup'], 'precision')} | {f(pr[f'vdb{v}_{k}-vdb{v}_dedup'], 'recall')} |\n"
    out += f"| duplicates removed: 10 cm − 5 cm | {f(pr['vdb10_dedup-vdb5_dedup'], 'precision')} | {f(pr['vdb10_dedup-vdb5_dedup'], 'recall')} |\n"
    out += f"| 5 cm, duplicates removed: stated rule − weight 0 without hole filling | {f(pr['vdb5_dedup-vdb5_dedup_w0'], 'precision')} | {f(pr['vdb5_dedup-vdb5_dedup_w0'], 'recall')} |"
    return out


def classes(c):
    C = c["classes"]; out = "| Map | " + " | ".join(CLASSES) + " |\n|---|" + "---:|" * len(CLASSES) + "\n"
    out += "| 5 cm voxel means (control) | " + " | ".join(f"{C[k]['control']:.3f}" for k in CLASSES) + " |\n"
    for n, lab in SHORT.items():
        out += f"| {lab} | " + " | ".join(minus(f"{C[k][n]['recall']:.3f} ({C[k][n]['diff']:+.3f})") for k in CLASSES) + " |\n"
    return out.rstrip("\n")


def runtime(c):
    rt = c["runtime"]
    return "\n".join(["| Setting | median (s) | 95th percentile (s) | largest (s) |", "|---|---:|---:|---:|"] + [
        f"| {lab} | {rt[n]['sweep_s_median']:.3f} | {rt[n]['sweep_s_p95']:.3f} | {rt[n]['sweep_s_max']:.3f} |" for n, lab in SHORT.items()])


def totals(c):
    rt = c["runtime"]
    return "\n".join(["| Setting | integration (min) | extraction (s) | peak memory (GB) |", "|---|---:|---:|---:|"] + [
        f"| {lab} | {rt[n]['integrate_s'] / 60:.1f} | {rt[n]['extract_s']:.1f} | {rt[n]['peak_gb']:.2f} |" for n, lab in SHORT.items()])


if __name__ == "__main__":
    runs = Path(sys.argv[1]); c = json.loads((runs / "ch19/vdb/full/vdb.json").read_text())
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    print(figures.save(figure(plt, c), ROOT / "docs/assets/ch19/settings", "../assets/ch19/settings", ALT))
    doc = DOC.read_text()
    for name, fn in (("vdb-table", scores), ("size-table", sizes), ("pairs-table", pairs), ("class-table", classes), ("runtime-table", runtime), ("total-table", totals)):
        doc = put(doc, name, fn(c))
    DOC.write_text(doc); print("updated", DOC)
