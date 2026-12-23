"""Section 1.6: how far a turn of 0.1 degrees moves the end of a ray, at 5, 20 and 60 m.  python -m labs.ch01.chart_ray"""
import numpy as np
from labs.plate import BLUE, GREY, INK, ORANGE, plate, plt

ANGLE = np.radians(0.1)
rho = np.array([5, 20, 60]); shift = 100 * 2 * rho * np.sin(ANGLE / 2)          # chord, in centimetres
assert np.allclose(shift.round(1), [0.9, 3.5, 10.5])                          # by hand: 1.75e-3 rad times the range
fig, ax = plt.subplots(figsize=(7.6, 3.1))
ax.plot([0, 63], [0, 0], color=GREY, lw=1.6); ax.plot([0, 63], [0, 63 * 100 * ANGLE], color=BLUE, lw=1.6)
for r, s in zip(rho, shift):
    ax.annotate("", (r, s), (r, 0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.8, shrinkA=0, shrinkB=0, mutation_scale=9 if r > 5 else 5))
    ax.annotate(f"{s:.1f} cm", (r, s), xytext=(-5, 5) if r > 5 else (-14, 14), textcoords="offset points", ha="right" if r > 5 else "left", color=ORANGE)
ax.plot(0, 0, "o", color=INK, ms=5, clip_on=False)
ax.annotate("true ray", (38, 0), xytext=(0, -4), textcoords="offset points", ha="center", va="top", color=GREY)
ax.annotate("turned by 0.1°", (38, 38 * 100 * ANGLE), xytext=(6, -4), textcoords="offset points", va="top", color=BLUE)
ax.set(xlim=(0, 63), ylim=(-1.4, 12.5), xticks=[0, 5, 20, 40, 60], yticks=[0, 5, 10], xlabel="distance from the sensor (m)", ylabel="sideways (cm)")
plate(fig, "01-what-3d-map-reconstruction-is", "ray",
      "Two rays from one sensor, 0.1 degrees apart. The gap between them, marked by arrows, is 0.9 cm at 5 m, 3.5 cm at 20 m and 10.5 cm at 60 m.")
