"""Draw the picture that opens Chapter 33: the full reconstruction's trajectory on the reference, coloured by its error.

    python labs/ch33/chart.py OUT_STEM        writes OUT_STEM{,-dark,-narrow,-narrow-dark}.webp and prints the HTML

Reads results/ch33/diag_lever.json (positions of the full run, scored with the lever arm in metres) and the reference
trajectory of the walk. Known answer: the RMS of the drawn errors is the ATE in the same file.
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
from labs.ch33.sfm import KEY  # noqa: E402
from recon3d import spires as SP  # noqa: E402

ALT = ("Plan of the walk through two quadrangles. The dots of the reconstruction lie on the grey line of the reference. "
       "Their colour shows the distance between the two, a few centimetres everywhere.")


def main(stem):
    res = json.loads((ROOT / "results/ch33/diag_lever.json").read_text()); tr = res["track_full"]; t, P = np.array(tr["t"]), np.array(tr["P"])
    ts, T = SP.tum(SP.seq_dir(KEY) / "processed/trajectory/gt-tum.txt"); G = SP.interp(ts, T, t)[:, :3, 3]
    e = np.linalg.norm(P - G, axis=1); rms = float(np.sqrt(np.nanmean(e ** 2)))
    print(f"RMS of the drawn errors {rms:.4f} m, largest {np.nanmax(e):.3f} m", file=sys.stderr)
    assert abs(rms - res["full"]["new"]["ate_m"]) < 1e-6, "the drawn errors do not give the recorded ATE"
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.color": "#e4e0d8", "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.4, 4.6)); m = (ts >= t[0]) & (ts <= t[-1])
    ax.plot(*T[m, :2, 3].T, c="#8a867c", lw=1); s = ax.scatter(*P[:, :2].T, c=100 * e, s=14, cmap="viridis", vmin=0)
    ax.set(aspect="equal", xlabel="x (m)", ylabel="y (m)"); fig.colorbar(s, label="distance from the reference (cm)", shrink=.8)
    print(figures.save(fig, stem, f"../assets/ch33/{Path(stem).name}", ALT))


if __name__ == "__main__":
    main(sys.argv[1])
