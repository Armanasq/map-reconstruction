"""Draw the two distances of a voxel, a thin wall fused from both sides, and the lines through one cell, for Sections 18.2,
18.3 and 18.6.

    python -m labs.ch18.drawings [OUT_DIR]

Run from the repository root; no recording is needed. The lengths in `distances`, the mean and its changes of sign in `walls`
and the ends of the lines in `cells` are computed, not placed by hand. Writes {distances,walls,cells}*.webp to OUT_DIR
(docs/assets/ch18 if not given) and prints the lines for the pages. It stops if a value is not the one of the page's formula.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "docs/tools"))
import figures                                                         # noqa: E402
from recon3d.tsdf import add, ramp                                     # noqa: E402

INK, SOFT, WALL = "#4a4741", "#8a8780", "#d9d9d6"
BLUE, ORANGE, GREEN = "#1f6fc9", "#d1551a", "#0a8f73"
WHITE = dict(facecolor="white", edgecolor="none", pad=1.0)


def known(name, got, want, within=1e-9):
    """A value of the drawing against the one the page's formula gives."""
    if abs(got - want) > within:
        raise SystemExit(f"{name}: {got:.4f}, on the page {want:.4f}")
    print(f"  {name}: {got:.4f} (on the page {want:.4f})", file=sys.stderr)


def bare(ax, x, y):
    """Axes without scales, one unit as long in both directions."""
    ax.set(xlim=x, ylim=y, xticks=[], yticks=[], aspect="equal")
    ax.spines[:].set_visible(False)


def distances():
    """A beam at 50 degrees from the normal, seen from the side, and a voxel beside it. Units: 1 is about 6 cm for a voxel of 5 cm."""
    slant, t, e, half = np.radians(50), 2.5, 0.95, 0.4
    n, p, u = np.array([0, 1.0]), np.zeros(2), np.array([np.sin(slant), -np.cos(slant)])
    side = -e * np.array([np.cos(slant), np.sin(slant)]); o = p - 4.6 * u; c = p - t * u + side; foot = c - side
    proj = np.linalg.norm(p - o) - (c - o) @ u; line = np.sign(proj) * np.linalg.norm(p - c); s = (c - p) @ n
    known("projective distance", proj, t); known("straight-line distance", line, np.hypot(t, e)); known("true distance", s, t * np.cos(slant) + side @ n)

    fig, ax = plt.subplots(figsize=(8.0, 4.7)); bare(ax, (-4.3, 1.95), (-0.42, 3.25))
    ax.add_patch(Rectangle((-4.3, -0.4), 6.25, 0.4, color=WALL, lw=0)); ax.plot([-4.3, 1.95], [0, 0], color=INK, lw=1.6)
    ax.add_patch(Rectangle(c - half, 2 * half, 2 * half, fill=False, ec=SOFT, lw=1.2))
    ax.plot(*np.c_[o, p], color=INK, lw=1.1)
    ax.annotate("", o + 1.05 * u, o, arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.2, shrinkA=0, shrinkB=0))
    ax.annotate("", 1.25 * n, p, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, shrinkA=0, shrinkB=0))
    ax.add_patch(Arc(p, 1.5, 1.5, theta1=90, theta2=90 + np.degrees(slant), color=INK, lw=1.2))
    # where the projective distance is zero: across the beam
    q = np.array([np.cos(slant), np.sin(slant)]); ax.plot(*np.c_[p, 2.1 * q], color=BLUE, lw=1.4, ls=(0, (4, 3)))
    ax.plot(*np.c_[foot, p], color=BLUE, lw=3.2, solid_capstyle="butt")
    ax.plot(*np.c_[c, p], color=ORANGE, lw=2.4)
    ax.plot(*np.c_[c, [c[0], 0]], color=GREEN, lw=2.4)
    ax.plot(*np.c_[foot, c], color=SOFT, lw=1.4, ls=(0, (2, 2)))
    k = 0.17; ax.plot(*np.c_[foot + k * u, foot + k * u - k * q, foot - k * q], color=SOFT, lw=1.1)
    ax.plot(*np.c_[o, p, c], ls="", marker="o", ms=6.5, color=INK)

    def put(at, s, colour=INK, **k):
        ax.text(*at, s, color=colour, fontsize=12, **{"ha": "center", "va": "center", **k})
    put(o + [-.17, .02], r"sensor $\mathbf{o}$", ha="right"); put(o + .62 * u + .24 * q, r"$\mathbf{u}$"); put(p + [0, -.21], r"$\mathbf{p}$")
    put(c + [-.19, .17], r"$\mathbf{c}$"); put([.2, 1.2], r"$\mathbf{n}$"); put(.95 * np.array([-np.sin(slant / 2), np.cos(slant / 2)]), r"$\theta$")
    put(.72 * foot + .28 * c + [-.2, .1], r"$\mathbf{e}$"); put(foot * .8 + .17 * q, r"$d_\mathrm{proj} = t$", BLUE, ha="left", va="bottom")
    put(c * .56 + [0, -.1], r"$d_\mathrm{line}$", ORANGE, va="top"); put([c[0] - .16, .2], r"$s$", GREEN)
    put(1.45 * q + [.2, -.1], "$d_\\mathrm{proj} = 0$", BLUE, ha="left", va="top"); put([1.85, -.2], "wall", ha="right"); put(c + [-half - .1, 0], "voxel", ha="right")
    return fig


def walls(T=5.0, tau=15.0):
    """A wall of T cm from a = 0 to b = T, read once from each side with a band of tau cm; the mean on a grid of 0.01 cm."""
    a, b = 0.0, T; x = np.round(np.arange(-28, 33.005, 0.01), 2); far = 1000.0
    front, behind = ramp(x, a, tau), ramp(far - x, far - b, tau)
    D, W = np.zeros(len(x)), np.zeros(len(x)); add(D, W, front); add(D, W, behind)
    i = np.flatnonzero((D[1:] > 0) != (D[:-1] > 0)); left, right = (x[i] + x[i + 1]) / 2
    known("number of changes of sign", len(i), 2); known("front found", left, b - tau, .011); known("back found", right, a + tau, .011)
    known("thickness", right - left, max(T, 2 * tau - T), .021); known("mean between them", D[len(x) // 2], -T / 2)

    fig, ax = plt.subplots(figsize=(8.2, 4.6)); ax.spines[["top", "right"]].set_visible(False)
    ax.axvspan(a, b, color=WALL, lw=0); ax.axhline(0, color=SOFT, lw=1.2, ls=(0, (5, 3)))
    ax.plot(x, D, color=BLUE, lw=4.2, solid_joinstyle="round"); ax.plot(x, front, color=GREEN, lw=1.7); ax.plot(x, behind, color=GREEN, lw=1.7, ls=(0, (4, 2)))
    for v in (left, right):
        ax.plot([v, v], [-28.5, 24], color=ORANGE, lw=1.8)

    def span(v, w, y, s, colour):
        ax.annotate("", (w, y), (v, y), arrowprops=dict(arrowstyle="<->", color=colour, lw=1.3, shrinkA=0, shrinkB=0))
        ax.text((v + w) / 2, y + .7, s, color=colour, ha="center", va="bottom", fontsize=10)
    span(left, right, 22, r"$T' = 2\tau - T$", ORANGE)
    span(a, a + tau, -22, r"$\tau$", INK); span(b - tau, b, -27.5, r"$\tau$", INK)
    ax.text((a + b) / 2, 17, "$T$", ha="center", va="center", fontsize=10, color=INK)
    ax.text(12.6, -14.6, "$a - x$", color=GREEN, ha="right", va="center", fontsize=10); ax.text(-7.8, -14.6, "$x - b$", color=GREEN, ha="left", va="center", fontsize=10)
    ax.text(right + 1.2, -T / 2 - 2.5, "mean, $-T/2$", color=BLUE, ha="left", va="center", fontsize=10)
    ax.set(xlim=(-28, 33), ylim=(-30, 27), xlabel="depth behind the true front (cm)", ylabel="signed distance (cm)", yticks=[-15, 0, 15])
    ticks = {-25: "−25", b - tau: "−10\n$b-\\tau$", a: "0\n$a$", b: "5\n$b$", a + tau: "15\n$a+\\tau$", 30: "30"}
    ax.set_xticks(list(ticks), list(ticks.values()))
    return fig


def ends(D):
    """Where the sides of a cell with corner values D (2, 2) change sign, as {side: (row, column)}."""
    share = lambda v, w: v / (v - w)
    sides = dict(top=((0, 0), (0, 1)), right=((0, 1), (1, 1)), bottom=((1, 0), (1, 1)), left=((0, 0), (1, 0)))
    return {k: np.add(a, share(D[a], D[b]) * np.subtract(b, a)) for k, (a, b) in sides.items() if (D[a] < 0) != (D[b] < 0)}


def cells():
    """One corner behind the surface, and two diagonal ones with both ways to join the four ends."""
    from skimage.measure import find_contours
    one, two = np.array([[-1.0, 3], [2, 5]]), np.array([[-1.0, 1], [1, -3]])
    E, F = ends(one), ends(two)
    known("share along the top side", E["top"][1], 1 / 4); known("share along the left side", E["left"][0], 1 / 3)
    plus, minus = [("top", "left"), ("right", "bottom")], [("top", "right"), ("left", "bottom")]
    order = lambda pairs: sorted(sorted(tuple(np.round(q, 6)) for q in s) for s in pairs)
    for D, X, joins, how in ((one, E, [("top", "left")], "low"), (two, F, plus, "high"), (two, F, minus, "low")):    # against another program
        other = order([c[[0, -1]] for c in find_contours(D, 0, fully_connected=how)]); mine = order([(X[a], X[b]) for a, b in joins])
        if other != mine:
            raise SystemExit(f"skimage draws {other}, the figure {mine}")

    fig, ax = plt.subplots(figsize=(7.4, 3.4)); step = 1.55; bare(ax, (-.16, 2 * step + 1.16), (1.27, -.74))
    at = lambda q, k: (q[1] + k * step, q[0])
    corner = lambda *q: np.array(q, float)
    inside = [[corner(0, 0), E["top"], E["left"]]], [[corner(0, 0), F["top"], F["left"]], [corner(1, 1), F["right"], F["bottom"]]], \
             [[corner(0, 0), F["top"], F["right"], corner(1, 1), F["bottom"], F["left"]]]
    titles = "one corner\nbehind", "plus\nconnected", "minus\nconnected"
    for k, (D, X, joins) in enumerate(((one, E, [("top", "left")]), (two, F, plus), (two, F, minus))):
        for area in inside[k]:
            ax.add_patch(Polygon([at(q, k) for q in area], color=WALL, lw=0))
        ax.add_patch(Rectangle((k * step, 0), 1, 1, fill=False, ec=SOFT, lw=1.2))
        for a, b in joins:
            ax.plot(*zip(at(X[a], k), at(X[b], k)), color=ORANGE, lw=2.6)
        ax.plot(*zip(*[at(q, k) for q in X.values()]), ls="", marker="o", ms=6, color=ORANGE)
        for (i, j), v in np.ndenumerate(D):
            ax.plot(*at((i, j), k), ls="", marker="o", ms=8, mew=1.6, mec=INK, mfc=INK if v < 0 else "white")
            ax.text(j + k * step, i + (.1 if i else -.1), f"{v:+.0f}".replace("-", "−"), ha="center", va="top" if i else "bottom", fontsize=10, color=INK)
        ax.text(k * step + .5, -.52, titles[k], ha="center", va="center", fontsize=10, color=INK)
    return fig


ALT = dict(
    distances="Side view of a horizontal wall with its normal n pointing up. A beam u comes from the sensor o at the upper left and ends at p on the wall, at the angle "
              "theta from n. The voxel c lies below the beam, a step e at right angles away from it. A thick blue line along the beam, from the foot of e to p, is "
              "the projective distance t. An orange line from c to p is the straight-line distance, a little longer. A short green line from c straight down to the wall is the true "
              "distance s, about a third of either. A dashed blue line through p at right angles to the beam marks where the projective distance is zero.",
    walls="Signed distance against depth for a wall 5 cm thick with a band of 15 cm. The reading from the front falls from +15 to -15 cm and ends 15 cm behind the front. The "
          "reading from behind is its mirror image and begins 15 cm before the back. Between these two ends the mean is flat at -2.5 cm. It jumps from +10 to -2.5 cm at -10 cm and "
          "back at +15 cm, so the wall found between the two jumps is 25 cm thick.",
    cells="Three square cells with signed distances at their corners. First, one corner at -1 beside +3 and +2: a line cuts this corner off, a quarter and a third of the way along "
          "the two sides. Second and third, the same cell twice, with -1 and -3 at two diagonal corners and +1 at the others, so that all four sides change sign. In "
          "the second two lines cut off the negative corners and the positive ones stay connected. In the third two lines cut off the positive corners and the negative "
          "ones are connected.")


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/assets/ch18"
    for draw in (distances, walls, cells):
        name = draw.__name__; print(figures.save(draw(), out / name, f"../assets/ch18/{name}", ALT[name]))
