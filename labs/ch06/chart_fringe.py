"""Section 6.6: the corner of a projecting wall from above in one sweep, with the points in mid-air behind it.

    python -m labs.ch06.chart_fringe CH01_RUN

CH01_RUN holds tls.npz, the survey at 4 cm (Chapter 1). It is drawn for comparison and decides the colour of a return.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S
from labs.plate import BLUE, GREY, ORANGE, plate, plt

SWEEP, CORNER = 1016, np.array([61.58, 63.55])
with np.load(Path(sys.argv[1]) / "tls.npz") as z:
    off, tls = z["offset"], z["xyz"]
sw = S.Sweeps("kb04"); ts, T = S.tum(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); a = sw[SWEEP]
d = S.deskew(a[~S.dual_duplicate_mask(a)], ts, T); p, o = d["p"] - off, np.median(d["o"], 0) - off
back = CORNER - o[:2]; dist = np.linalg.norm(back); back /= dist; side = np.array([back[1], -back[0]])   # up the page: away from the sensor


def crop(x):
    x = x[(np.abs(x[:, 2] - o[2] + .2) < .9)]; q = np.c_[(x[:, :2] - CORNER) @ side, (x[:, :2] - CORNER) @ back]
    m = (np.abs(q[:, 0]) < .95) & (q[:, 1] > -.7) & (q[:, 1] < .85); return q[m], x[m]


wall, wall3 = crop(tls); ret, ret3 = crop(p); air = cKDTree(wall3).query(ret3)[0] > .12
print(f"sensor {dist:.1f} m away, {len(ret)} returns, {air.sum()} more than 12 cm from the survey")
fig, ax = plt.subplots(figsize=(6.4, 5.4))
ax.plot(*wall.T, ".", color="#8a8780", ms=4, mew=0, label="survey"); ax.plot(*ret[~air].T, "o", color=BLUE, ms=4, mew=0, label="return on a wall")
ax.plot(*ret[air].T, "X", color=ORANGE, ms=6, mew=0, label="return in mid-air")
ax.annotate("", (.72, -.1), (.72, -.62), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6)); ax.text(.68, -.36, "beams", ha="right", va="center", color=GREY)
ax.set(xlim=(-.95, .95), ylim=(-.7, .85), xlabel="across the beams (m)", ylabel="along the beams (m)"); ax.set_aspect("equal")
ax.legend(loc="center left", handletextpad=.1, markerscale=1.3)
plate(fig, "06-lidar-as-a-measuring-instrument", "fringe",
      "Seen from above, returns lie along a near wall that ends at a corner and along a second wall a metre behind it. Between the corner and the second wall a row of crosses marks returns where the survey has nothing.")
