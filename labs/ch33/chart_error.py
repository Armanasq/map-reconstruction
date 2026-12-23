"""Draw the error along the walk for Section 33.6: the full run as first scored and with the lever arm in metres.

    python labs/ch33/chart_error.py OUT_STEM        writes OUT_STEM{,-dark,-narrow,-narrow-dark}.webp and prints the HTML

Reads results/ch33/track.full.json (positions as first scored), results/ch33/diag_lever.json (the same model scored
again) and the reference trajectory. Known answers: the RMS of each curve is the ATE recorded for it.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "docs/tools")]
import figures  # noqa: E402
from recon3d import spires as SP  # noqa: E402

ALT = ("Two curves over 680 seconds of walk. The first score lies between 40 and 88 centimetres from the first second to the "
       "last. The corrected one stays below 9 centimetres.")


def main(stem):
    old = json.loads((ROOT / "results/ch33/track.full.json").read_text()); lever = json.loads((ROOT / "results/ch33/diag_lever.json").read_text())
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); curves = []
    for t, P, ate in ((old["t"], old["P_aligned"], lever["full"]["old"]["ate_m"]),
                      (lever["track_full"]["t"], lever["track_full"]["P"], lever["full"]["new"]["ate_m"])):
        t, P = np.array(t), np.array(P); G = SP.interp(ts, T, t)[:, :3, 3]; d = P - G; e = np.linalg.norm(d, axis=1)
        rms = float(np.sqrt(np.nanmean(e ** 2))); assert abs(rms - ate) < 1e-6, "a curve does not give its recorded ATE"
        v = SP.interp(ts, T, t + .5)[:, :3, 3] - SP.interp(ts, T, t - .5)[:, :3, 3]; n = np.linalg.norm(v, axis=1); m = n > .3
        along = np.sum(d[m] * v[m], 1) / n[m]
        print(f"RMS {rms:.4f} m, {np.nanmin(e):.3f} to {np.nanmax(e):.3f} m; along the walk, median {np.nanmedian(along):+.3f} m", file=sys.stderr)
        curves.append((t - old["t"][0], 100 * e))
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.color": "#e4e0d8", "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    for (t, e), c, name in zip(curves, ("#f47230", "#257de0"), ("as first scored", "corrected")):
        ax.plot(t, e, c=c, lw=1.4, label=name)
    ax.set(xlabel="time along the walk (s)", ylabel="distance from the reference (cm)", ylim=(0, 105)); ax.legend(ncols=2, loc="upper right")
    print(figures.save(fig, stem, f"../assets/ch33/{Path(stem).name}", ALT))


if __name__ == "__main__":
    main(sys.argv[1])
