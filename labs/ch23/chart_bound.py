"""The figure that opens Chapter 23: the bound of two fits against the bound at the true parameters.

    python labs/ch23/chart_bound.py       # writes docs/assets/ch23/bound{,-dark,-narrow,-narrow-dark}.webp, prints the HTML

A fit's bound holds the firings' terms and the prior and entropy of existence. Elements that no firing reaches keep the
existence they started with and add a constant; it is left out here for the fits and for the truth
(results/ch23/joint/bounds.json, from quick.py's passes over the same events)."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs/tools"))
import figures                                                               # noqa: E402

ALT = ("The bound of two fits over 150 iterations. The fit started at the true parameters crosses the dashed line of the true parameters at about iteration "
       "10 and ends well above it. The fit started from the data rises until about iteration 40 and stays a little below the line.")


def main():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    ref = json.loads((ROOT / "results/ch23/joint/bounds.json").read_text())["small"]; fig, ax = plt.subplots(figsize=(7, 3.2))
    for lab, key, c in (("started at the truth", "smoke_truth", "#f47230"), ("started from the data", "smoke", "#257de0")):
        b = np.array(json.loads((ROOT / f"results/ch23/{key}.batch.json").read_text())["B1"]["bounds"]) - ref[key]["prior_unreached"]
        x = np.linspace(0, 150, len(b)); k = b > 66000; ax.plot(x[k], b[k], lw=2, color=c, label=lab); print(lab, round(b[-1], 1), round(b[-1] - ref["truth"]["total"], 1), "first above the truth at", x[np.argmax(b > ref["truth"]["total"])])
    ax.axhline(ref["truth"]["total"], color="#4a4741", lw=1.2, ls="--", label="true parameters"); ax.set_xlabel("iteration"); ax.set_ylabel("bound"); ax.set_ylim(66000, 72500)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}"); ax.legend(frameon=False, loc="lower right")
    print(figures.save(fig, ROOT / "docs/assets/ch23/bound", "../assets/ch23/bound", ALT))


if __name__ == "__main__":
    main()
