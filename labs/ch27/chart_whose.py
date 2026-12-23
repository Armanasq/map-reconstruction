"""The figure of Section 27.7: registration, reference and gyroscope compared two by two.

    python labs/ch27/chart_whose.py        # writes docs/assets/ch27/three-sources{,-dark,-narrow,-narrow-dark}.webp, prints the HTML

From results/ch27/diag_whose.json, sweeps one apart, de-skewed with the reference. Each triangle has the three median
differences as its sides, for the two rules for the normals, both at one scale."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs/tools"))
import figures                                                               # noqa: E402

HUE = dict(reference="#161616", gyroscope="#0a8f73", registration="#d1551a")


def main():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlelocation": "left", "axes.titlesize": 10})
    rec = json.loads((ROOT / "results/ch27/diag_whose.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 2.6)); said = []
    for ax, key, title in zip(axs, ("lab, 1 apart", "k20, 1 apart"), ("Normals from up to 20 neighbours within 1 m", "Normals from the 20 nearest neighbours")):
        d = rec[key]["difference_median_deg"]; g, r, v = d["reference-gyroscope"], d["A-reference"], d["A-gyroscope"]
        y = (g * g + r * r - v * v) / (2 * g); at = dict(reference=(0, 0), gyroscope=(0, g), registration=(np.sqrt(r * r - y * y), y))
        said.append((g, v, r))
        for a, b, size, off, ha in (("reference", "gyroscope", g, (-6, 0), "right"), ("gyroscope", "registration", v, (3, 6), "left"), ("reference", "registration", r, (3, -7), "left")):
            (x0, y0), (x1, y1) = at[a], at[b]
            ax.plot([x0, x1], [y0, y1], color="#9d9a94", lw=1.4, zorder=1)
            ax.annotate(f"{size:.2f}°", ((x0 + x1) / 2, (y0 + y1) / 2), xytext=off, textcoords="offset points", ha=ha, va="center" if off[0] else "bottom" if off[1] > 0 else "top")
        for (n, (x, yy)), mk, off, ha in zip(at.items(), "osD", ((-4, -13), (-4, 9), (8, 0)), ("center", "center", "left")):
            ax.plot(x, yy, mk, ms=8, color=HUE[n]); ax.annotate(n, (x, yy), xytext=off, textcoords="offset points", ha=ha, va="center", color=HUE[n])
        ax.set(xlim=(-.075, .43), ylim=(-.045, .145), aspect="equal", title=title); ax.axis("off")
    alt = "Two triangles at one scale, with reference, gyroscope and registration at the corners. " + " ".join(
        f"{n}: gyroscope to reference {a:.2f} degrees, gyroscope to registration {b:.2f}, reference to registration {c:.2f}."
        for n, (a, b, c) in zip(("With normals within 1 m", "With the 20 nearest neighbours"), said))
    print(figures.save(fig, ROOT / "docs/assets/ch27/three-sources", "../assets/ch27/three-sources", alt))


if __name__ == "__main__":
    main()
