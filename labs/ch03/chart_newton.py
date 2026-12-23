"""Section 3.4: Gauss-Newton on r(x) = x^2 - 2 from a good and from a bad start.  python -m labs.ch03.chart_newton"""
import numpy as np
from labs.plate import BLUE, GREY, INK, ORANGE, plate, plt

r = lambda x: x * x - 2
step = lambda x: x - r(x) / (2 * x)                                           # the zero of the tangent at x
assert step(1) == 1.5 and round(step(1.5), 4) == 1.4167 and round(step(.1), 2) == 10.05
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.5))
for ax, x0, n, lo, hi, title in ((axs[0], 1.0, 2, .9, 1.7, "Start at x = 1"), (axs[1], .1, 1, -.4, 11, "Start at x = 0.1")):
    x = np.linspace(lo, hi, 300); ax.plot(x, r(x), color=BLUE, lw=1.8); ax.axhline(0, color=GREY, lw=1)
    a = x0
    for k in range(n):
        b = step(a); ax.plot([a, b], [r(a), 0], color=ORANGE, lw=1.6, ls="--"); ax.plot([b, b], [0, r(b)], color=GREY, lw=1, ls=":")
        ax.plot(a, r(a), "o", color=INK, ms=5); a = b
    ax.plot(a, r(a), "o", color=INK, ms=5); ax.set(title=title, xlabel="x", xlim=(lo, hi))
a, b = axs
for x, t, dx, dy, ha in ((1, "$x_0$ = 1", 8, -3, "left"), (1.5, "$x_1$ = 1.5", -8, 4, "right"), (step(1.5), "$x_2$ = 1.4167", -4, 9, "right")):
    a.annotate(t, (x, r(x)), xytext=(dx, dy), textcoords="offset points", ha=ha)
a.annotate("tangent", (1.22, -.56), xytext=(8, -8), textcoords="offset points", color=ORANGE); a.set(ylabel="r(x) = x² − 2", ylim=(-1.25, .95))
b.annotate("$x_0$ = 0.1", (.1, r(.1)), xytext=(2, -8), textcoords="offset points", va="top"); b.annotate("$x_1$ = 10.05, r = 99", (step(.1), r(step(.1))), xytext=(-8, 3), textcoords="offset points", ha="right")
b.annotate("tangent", (5, -1), xytext=(0, 7), textcoords="offset points", ha="center", color=ORANGE); b.set(ylim=(-18, 118))
plate(fig, "03-mathematical-toolkit", "newton",
      "Two panels with the parabola x squared minus 2. From 1 the tangent meets zero at 1.5, and the tangent there meets it at 1.4167, close to the root. From 0.1 the tangent is almost flat and meets zero at 10.05, where the residual is 99.")
