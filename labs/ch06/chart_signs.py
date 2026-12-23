"""Section 6.8: the residuals of one synthetic wall patch, with normals of mixed sign and with every normal turned to the sensor.

    python -m labs.ch06.chart_signs

One 0.5 m patch of the wall of the hands-on page: 1 cm noise along the beam, and a pose error that puts the whole patch 3 cm off.
"""
import numpy as np
from labs.plate import BLUE, GREY, INK, ORANGE, plate, plt

M = 160; g = np.random.default_rng(2)
hit = np.c_[np.full(M, 5.0), g.uniform(0, .5, M), g.uniform(0, .5, M)]; u = hit / np.linalg.norm(hit, axis=1)[:, None]
p = hit + u * g.normal(0, .01, M)[:, None] + [-.03, 0, 0]                       # three centimetres in front of the wall
n = np.tile([1.0, 0, 0], (M, 1)) * g.choice([-1, 1], M)[:, None]; away = (u * n).sum(1) > 0
turned = np.where(away[:, None], -n, n); sd = lambda x: 1.4826 * np.median(np.abs(x - np.median(x))) * 100
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.3), sharey=True)
for ax, nn, title in ((axs[0], n, "Signs as PCA left them"), (axs[1], turned, "Every normal turned to the sensor")):
    r = ((p - hit) * nn).sum(1) * 100; print(title, f"median {np.median(r):.2f} cm, robust sd {sd(r / 100):.2f} cm")
    ax.axhline(0, color=GREY, lw=1); ax.axhline(np.median(r), color=INK, lw=1.4, ls="--", label="median")
    ax.plot(hit[~away, 1] * 100, r[~away], "o", color=BLUE, ms=4.5, mew=0, label="normal pointed to the sensor"); ax.plot(hit[away, 1] * 100, r[away], "X", color=ORANGE, ms=6, mew=0, label="normal pointed away")
    ax.set(title=f"{title}\nspread {sd(r / 100):.1f} cm", xlabel="position on the wall (cm)", xlim=(-1, 51), ylim=(-10.5, 6.5))
axs[0].set_ylabel("residual along the normal (cm)"); axs[0].legend(loc="lower left", ncols=1, handletextpad=.1)
plate(fig, "06-lidar-as-a-measuring-instrument", "signs",
      "Two panels of residuals against position on one patch. With mixed signs the returns form two bands, at plus and minus 3 cm. With all normals towards the sensor they form one band at plus 3 cm.")
