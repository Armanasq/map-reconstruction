"""Figure 22.1: how far apart the two echoes of one firing are, over every sweep of the walk.

    python labs/ch22/chart.py RUNS_DIR

RUNS_DIR holds ch22/firing/full/firing_model.json. Writes docs/assets/ch22/separation.webp and separation-dark.webp:
the count of two-echo slots per 1 cm of separation, on a log scale, with the separation at which two equal Gaussian
pulses of SP = 0.155 m split (2 SP). One series, so no legend.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import themed                                           # noqa: E402


def _figure(plt, T, m, dst):
    import numpy as np
    e = np.array(m["separation_hist"]["edges_m"]); c = np.array(m["separation_hist"]["counts"], float)
    fig, ax = plt.subplots(figsize=(8.5, 3.6), dpi=150)
    ax.bar(e[:-1], np.where(c > 0, c, np.nan), width=0.0085, align="edge", color=T["s1"], lw=0)
    ax.set_yscale("log"); ax.set_xlim(0, 3); ax.set_xlabel("separation of the two echoes of a slot (m)"); ax.set_ylabel("slots per 1 cm")
    ax.axvline(0.31, color=T["ink2"], lw=1.2, ls="--")
    ax.set_ylim(0.5, 2e5); ax.text(0.33, 1.2e5, "2 SP = 0.31 m: two equal pulses split", color=T["ink2"], fontsize=8, va="top")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color=T["rule"], lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(dst, format="webp", pil_kwargs=dict(quality=85)); plt.close(fig)


def main(runs):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = json.loads((Path(runs) / "ch22/firing/full/firing_model.json").read_text())["measured"]
    dst = ROOT / "docs/assets/ch22/separation.webp"; dst.parent.mkdir(parents=True, exist_ok=True)
    for T, out, rc in themed(dst):
        with plt.rc_context(rc):
            _figure(plt, T, m, out)
    print("wrote", dst)


if __name__ == "__main__":
    main(sys.argv[1])
