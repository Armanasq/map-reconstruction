"""The figure and the tables of the Chapter 18 lab page, from labs.ch18.fusion.

    python labs/ch18/chart.py RUNS_DIR                       # RUNS_DIR/ch18/fusion/full/fusion.json; `results` works too

Writes docs/assets/ch18/fusion.webp, -dark, -narrow and -narrow-dark, prints their HTML, and fills the two tables of the page.
First panel: median error of the mesh on the sphere and the plane for each distance, with the limits. Second panel: precision and
recall of each fused mesh minus the 5 cm voxel means, and of the two meshes against each other, with 95 % intervals of the paired
block bootstrap."""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "docs/tools")]
import figures                                                               # noqa: E402
from labs.ch01.chart import put                                              # noqa: E402
from recon3d.docpages import ChapterDoc                                      # noqa: E402

DOC = ChapterDoc("18-truncated-signed-distance-fusion")
KINDS = (("euclid", "straight-line distance", "#d1551a"), ("proj", "projective distance", "#1f6fc9"))      # hues of the hands-on page
SCORES = (("precision", "#0a8f73", "o"), ("recall", "#6a4ce2", "D"))
PAIRS = (("euclid-points", "straight-line\n− voxel means"), ("proj-points", "projective\n− voxel means"), ("proj-euclid", "projective\n− straight-line"))
ALT = ("Two panels. First, bars of the median error of the fused mesh on two known surfaces: on the sphere 2.45 mm for the straight-line distance and "
       "2.75 mm for the projective distance, under a limit of 5 mm; on the noisy plane 2.11 mm and 0.68 mm, against a limit of 2 mm that the "
       "straight-line distance misses. Second, on the whole walk, each fused mesh minus the 5 cm voxel means: precision about +0.04 and recall about "
       "−0.06 for both distances, and the projective minus the straight-line mesh close to zero on both.")


def figure(plt, c):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#d9d9d6",
                         "axes.titlelocation": "left", "axes.titlesize": 10})
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.9), gridspec_kw=dict(width_ratios=[1, 1.1]))
    tests = (("sphere\nradius 1 m", c["T1"], 5.0), ("plane\n1 cm noise", c["plane"], 2.0))
    for i, (_, res, lim) in enumerate(tests):
        for j, (k, lab, col) in enumerate(KINDS):
            v = res[k]["median_abs_mm"]; x = i + (j - 0.5) * 0.34
            a.bar(x, v, width=0.32, color=col, label=lab if i == 0 else None)
            a.annotate(f"{v:.2f}", (x, v), xytext=(0, 3), textcoords="offset points", ha="center")
        a.hlines(lim, i - 0.42, i + 0.42, color="k", lw=1.2, linestyles="--")
        a.annotate(f"{lim:g} mm", (i + 0.42, lim), xytext=(0, 3), textcoords="offset points", ha="right")
    a.set_xticks([0, 1], [t[0] for t in tests]); a.set_ylabel("median error of the vertices (mm)"); a.set_ylim(0, 7)
    a.grid(False, axis="x"); a.legend(loc="upper right"); a.set_title("Two known surfaces")
    for j, (m, col, mark) in enumerate(SCORES):
        for k, (pair, _) in enumerate(PAIRS):
            q = c["pairs"][pair]
            b.errorbar(q[m], k + (j - 0.5) * 0.28, xerr=1.96 * q[m + "_se"], fmt=mark, ms=6, color=col, mec="w", mew=.6, elinewidth=1.8, capsize=3,
                       label=m if k == 0 else None)
    b.axvline(0, color="k", lw=1); b.set_yticks(range(len(PAIRS)), [r[1] for r in PAIRS]); b.set_ylim(2.6, -.6); b.grid(False, axis="y")
    b.set_xticks([-.08, -.04, 0, .04, .08], ["−0.08", "−0.04", "0", "+0.04", "+0.08"]); b.set_xlim(-.085, .085)
    b.set_xlabel("difference in the score at 5 cm"); b.legend(loc="lower left"); b.set_title("The whole walk")
    figures.on_phone(b, ratio=.75, key_below=True)
    return fig


def signed(q, m):
    return f"{q[m]:+.4f} ({q[m + '_se']:.4f})".replace("-", "−")


def scores(c):
    s, pr = c["scores"], c["pairs"]
    out = "| Map | precision at 5 cm<br>− voxel means (se) | recall at 5 cm<br>− voxel means (se) |\n|---|---:|---:|\n"
    out += f"| 5 cm voxel means | {s['points']['precision']:.4f} | {s['points']['recall']:.4f} |\n"
    for k, lab, _ in KINDS:
        out += f"| fused, {lab} | " + " | ".join(f"{s[k][m]:.4f}<br>{signed(pr[k + '-points'], m)}" for m in ("precision", "recall")) + " |\n"
    return out + "| projective − straight-line | " + " | ".join(signed(pr["proj-euclid"], m) for m in ("precision", "recall")) + " |"


def counts(c):
    out = f"| Map | voxels | triangles | samples |\n|---|---:|---:|---:|\n| 5 cm voxel means | | | {c['scores']['points']['samples']:,} |\n"
    return out + "\n".join(f"| fused, {lab} | {c['voxels'][k]:,} | {c['triangles'][k]:,} | {c['scores'][k]['samples']:,} |" for k, lab, _ in KINDS)


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = json.loads((Path(sys.argv[1]) / "ch18/fusion/full/fusion.json").read_text())
    print(figures.save(figure(plt, c), ROOT / "docs/assets/ch18/fusion", "../assets/ch18/fusion", ALT))
    DOC.write_text(put(put(DOC.read_text(), "fusion-table", scores(c)), "fusion-counts", counts(c))); print("updated", DOC)
