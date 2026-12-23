"""Draw the rule that decides which map points a camera sees, and what depth completion puts between two returns, for
Sections 37.1 and 37.2.

    python -m labs.ch37.drawings [OUT_DIR]

Run from the repository root; no recording is needed. Every decision in the drawings is computed from the geometry given
here: `gaps` with the 4 x 4 pixel cells, `discs` with colour.closed_image and colour.hidden, `between` with the course's
fisheye model. Writes {gaps,discs,between}*.webp to OUT_DIR (docs/assets/ch37 if not given), prints the lines for the
pages and the numbers behind the drawings. It stops if one of the hand calculations in `known` is not met.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "docs/tools"))
import figures                                                         # noqa: E402
from labs.ch37 import colour as C                                      # noqa: E402
from recon3d.camera import Fisheye                                     # noqa: E402

INK, SOFT, KEPT, WRONG, FREE = "#4a4741", "#8a8780", "#1f6fc9", "#d1551a", "#0a8f73"
CAM = Fisheye(697.5, 697.6, 720.0, 540.0, [-0.04, 0, 0, 0])
F, CELL, VOX = 697.0, C.CELL, C.VOX
SEEN = dict(ls="", marker="o", ms=6.5, color=KEPT)
GONE = dict(ls="", marker="x", ms=6.5, mew=1.6, color=SOFT)


def tolerance(d):
    return np.maximum(C.TOL, C.TOL_REL * d)


def known(name, got, want, within):
    """A value computed by the script against one worked out by hand."""
    if abs(got - want) > within:
        raise SystemExit(f"{name}: {got:.4f}, by hand {want:.4f}")
    print(f"  {name}: {got:.4f} (by hand {want:.4f})")


def close_up():
    """Top view: a surface at 5 m and a wall at 10 m, a point every 5 cm on both, six cells side by side."""
    n = 3; cell = lambda x, z: np.floor(np.arctan2(x, z) * F / CELL).astype(int)
    row = lambda z, shift: np.arange(-40, 41) * VOX + shift
    P = np.concatenate([np.c_[row(z, s), np.full(81, z)] for z, s in ((5.0, 0.012), (10.0, -0.025))])
    c = cell(*P.T); P, c = P[(c >= -n) & (c < n)], c[(c >= -n) & (c < n)]
    d = np.hypot(*P.T); nearest = np.array([d[c == k].min() for k in range(-n, n)])
    keep = d <= nearest[c + n] + tolerance(d); wall = P[:, 1] > 7
    return dict(P=P, keep=keep, wall=wall, empty=[k for k in range(-n, n) if nearest[k + n] > 7], n=n)


def flat():
    """Side view: the ground inside one cell, whose far border meets it at 10 m, 80 degrees from the normal."""
    d, theta, delta = 10.0, np.radians(80), CELL * np.sqrt(2) / F
    h = d * np.cos(theta); near = d / (np.cos(delta) + np.tan(theta) * np.sin(delta))
    x = np.linspace(np.sqrt(near**2 - h**2), np.sqrt(d**2 - h**2), 10); r = np.hypot(x, h)
    return dict(h=h, near=near, far=d, x=x, r=r, keep=r <= r.min() + tolerance(r))


def gaps():
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 4.3), layout="constrained"); q = close_up(); g = flat()
    a = ax[0]; a.set_title("Close to the camera, from above")
    end = 10.9; at = lambda k, z: 100 * z * np.tan(k * CELL / F)
    for k in q["empty"]:
        a.add_patch(Polygon([(0, 0), (end, at(k, end)), (end, at(k + 1, end))], fc=WRONG, alpha=0.16, ec="none"))
    for k in range(-q["n"], q["n"] + 1):
        a.plot([0, end], [0, at(k, end)], color=SOFT, lw=0.8)
    for z in (5.0, 10.0):
        a.plot([z, z], [at(-q["n"], z), at(q["n"], z)], color=INK, lw=1)
    X, Y = q["P"][:, 1], 100 * q["P"][:, 0]
    for m, style, name in ((q["keep"] & ~q["wall"], SEEN, "point of the surface, kept"), (~q["keep"], GONE, "hidden point, removed"),
                           (q["keep"] & q["wall"], dict(ls="", marker="D", ms=7, color=WRONG), "hidden point, kept by mistake")):
        a.plot(X[m], Y[m], label=name, **style)
    a.plot(0, 0, "s", color=INK, ms=9, clip_on=False); a.text(-0.2, 4.0, "camera", color=INK, ha="left")
    a.text(4.8, 11.5, "surface", color=INK, ha="center"); a.text(9.8, 20.5, "wall", color=INK, ha="center")
    a.set(xlabel="distance from the camera (m)", ylabel="across (cm)", xlim=(-0.4, 11.1), ylim=(-21, 24))
    a.spines[["top", "right"]].set_visible(False); a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    a = ax[1]; a.set_title("At a flat angle, from the side")
    # The cell is 0.45 m of ground, 10 m away. Its ground is drawn wide and the way to the camera short.
    show = lambda x: 4.4 + 4.6 * (x - g["x"][0]) / (g["x"][-1] - g["x"][0]); H = 4.0; X = show(g["x"])
    a.add_patch(Polygon([(0, H), (X[0], 0), (X[-1], 0)], fc=SOFT, alpha=0.14, ec="none"))
    for x in (X[0], X[-1]):
        a.plot([0, x], [H, 0], color=SOFT, lw=0.8)
    a.plot([0, 9.7], [0, 0], color=INK, lw=1); a.plot(0, H, "s", color=INK, ms=9, clip_on=False)
    a.plot([0.35, 2.2], [H, H], "--", color=SOFT, lw=0.8); a.text(2.4, H, "level", color=INK, va="center"); a.text(0, H + 0.35, "camera", color=INK)
    k = g["keep"]; a.plot(X[k], 0 * X[k], label="visible point, kept", **SEEN)
    a.plot(X[~k], 0 * X[~k], ls="", marker="X", ms=8.5, color=WRONG, mec="none", label="visible point, removed by mistake")
    a.text(2.75, 0.35, f"{g['near']:.2f} m", color=INK, ha="center"); a.text(5.7, 1.68, f"{g['far']:.2f} m", color=INK, ha="left")
    a.plot([X[-1], X[-1]], [0, 2.9], ":", color=INK, lw=1); a.text(X[-1] + 0.1, 3.05, "normal", color=INK, ha="center")
    arc = np.linspace(np.pi / 2, np.pi - np.arctan2(H, X[-1]), 30); a.plot(X[-1] + 1.7 * np.cos(arc), 1.7 * np.sin(arc), color=INK, lw=1)
    a.text(X[-1] - 0.62, 0.8, "80°", color=INK, ha="center", va="center")
    limit = show(np.sqrt((g["near"] + tolerance(g["far"]))**2 - g["h"]**2))
    for x1, y, s, colour in ((limit, -0.5, f"tolerance {tolerance(g['far']):.2f} m", KEPT), (X[-1], -1.6, f"range differs by {g['far'] - g['near']:.2f} m", WRONG)):
        a.annotate("", (x1, y), (X[0], y), arrowprops=dict(arrowstyle="|-|,widthA=0.3,widthB=0.3", color=colour, lw=1.4, shrinkA=0, shrinkB=0))
        a.text(X[0], y - 0.3, s, color=INK, ha="left", va="top")
    a.text(0, -1.5, "not to scale", color=INK); a.set(xlim=(-0.4, 9.9), ylim=(-2.5, 4.9)); a.axis("off")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), frameon=False)
    for a in ax:
        figures.on_phone(a, ratio=0.85)
    w = q["wall"]; print("gaps")
    known("width of a cell at 5 m, cm", 100 * 5 * np.tan(CELL / F), 100 * 5 * 4 / 697, 0.01)
    known("range difference in the cell, m", g["far"] - g["near"], 0.44, 0.005)
    print(f"  close: {2 * q['n']} cells, {len(q['empty'])} without a point of the surface; of {w.sum()} hidden wall points {(w & q['keep']).sum()} kept")
    print(f"  flat: {len(k)} points {100 * np.diff(g['x'])[0]:.1f} cm apart on {g['x'][-1] - g['x'][0]:.2f} m of ground, {(~k).sum()} removed; camera {g['h']:.2f} m above the ground")
    r, h = 10.0, 1.5; t = np.sqrt(r**2 - h**2) / h
    print(f"  camera at {h} m, far end at 10 m: {np.degrees(np.arctan(t)):.1f} deg, difference {r * (1 - 1 / (np.cos(CELL * 2**.5 / F) + t * np.sin(CELL * 2**.5 / F))):.2f} m")
    return fig


def discs():
    """The square of 1 m at 5 m in the image, and the rule of colour.visible for one hidden and one visible wall point."""
    g = np.linspace(-0.5, 0.5, 21); X, Y = np.meshgrid(g, g); S = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 5.0)]
    edge = CAM.project(np.array([[0.5, -0.5, 5.0]]))[0]                 # the corner drawn: right, top
    pick = np.array([edge + [-24, 24], edge + [5, 24]])                 # pixels of the two wall points, from the corner
    W = CAM.unproject(pick); W = W * (10.0 / W[:, 2:])
    P = np.vstack([S, W]); d = np.linalg.norm(P, axis=1); px = C.fine_pixels(CAM.project(P)); R = C.pixel_radius(CAM, P, VOX)
    z, second = C.closed_image(CAM, px, d, R); gone = C.hidden((z, second), px, d - tolerance(d))[-2:]
    at = lambda q: (q + 0.5) / C.FINE - 0.5 - edge                      # fine pixel -> image pixel, from the corner
    dots, test = at(px[:-2]), at(px[-2:]); R1 = R[:-2] / C.FINE; R2 = [second[v, u] / C.FINE for u, v in px[-2:]]
    a0 = -40, 30; u, v = np.meshgrid(np.linspace(*a0, 561), np.linspace(-24, 46, 561))
    out = np.min([np.hypot(u - p[0], v - p[1]) - r for p, r in zip(dots, R1) if p[0] > -75 and p[1] < 75], axis=0)
    fig, ax = plt.subplots(1, 3, figsize=(9.4, 3.9), layout="constrained")
    for i, a in enumerate(ax):
        a.contourf(u, v, out, levels=[-99, 0], colors=[KEPT], alpha=0.2); a.contour(u, v, out, levels=[0], colors=[KEPT], linewidths=1.2)
        a.plot([-40, 0, 0], [0, 0, 46], "--", color=INK, lw=1.2)
        a.plot(*dots.T, ls="", marker="o", ms=2.6, color=KEPT)
        a.set(xlim=a0, ylim=(46, -24), aspect="equal", xticks=[], yticks=[])
        for s in a.spines.values():
            s.set_color(SOFT)
        figures.on_phone(a, ratio=0.8)
    a = ax[0]; a.set_title("1. Every point of the square\nbecomes a disc")
    turn = np.linspace(0, 2 * np.pi, 121)
    for p, r in zip(dots, R1):
        a.plot(p[0] + r * np.cos(turn), p[1] + r * np.sin(turn), color=KEPT, lw=0.5, alpha=0.35)
    j = np.argmin(np.hypot(dots[:, 0] - dots[:, 0].max(), dots[:, 1] - 21)); p, r = dots[j], R1[j]
    a.add_patch(Circle(p, r, fc="none", ec=INK, lw=1.8, zorder=3)); a.annotate("", p + [r, 0], p, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, shrinkA=0, shrinkB=0))
    a.text(p[0] + r / 2, p[1] - 1, "$\\rho$", color=INK, ha="center", va="bottom", fontsize=11)
    a.text(-38, -20, "true outline of the square", color=INK, va="center"); a.annotate("", (-31, -0.5), (-31, -17.5), arrowprops=dict(arrowstyle="->", color=INK, lw=0.9, shrinkA=0, shrinkB=0))
    for a, title, q, r2, hid in zip(ax[1:], ("2. A wall point\nbehind the square", "3. A wall point\nbeside the square"), test, R2, gone):
        a.set_title(title); free = np.maximum(np.hypot(u - q[0], v - q[1]) - r2, -out)
        if free.min() < 0:
            a.contourf(u, v, free, levels=[-99, 0], colors=[FREE], alpha=0.55)
            a.text(29, 3, "not\ncovered", color=INK, ha="right", va="center"); a.annotate("", (15.3, 20), (20.5, 8), arrowprops=dict(arrowstyle="->", color=INK, lw=0.9, shrinkA=0, shrinkB=0))
        a.add_patch(Circle(q, r2, fc="none", ec=INK, lw=1.8, zorder=3))
        a.plot(*q, ls="", **(dict(marker="X", ms=10, color=SOFT, mec=INK, mew=0.8) if hid else dict(marker="o", ms=9, color=FREE, mec=INK, mew=0.8)))
        a.text(-38, -20, "covered everywhere: removed" if hid else "partly uncovered: kept", color=INK, va="center")
    a = ax[0]; a.plot([17, 27], [40, 40], color=INK, lw=1.4); a.text(22, 38.8, "10 px", color=INK, ha="center", va="bottom")
    print("discs"); known("radius of a disc, image pixels", R1[len(R1) // 2], 697.5 * np.arcsin(np.sqrt(3) * 0.05 / 5) + np.sqrt(0.5), 0.02)
    known("side of the square, image pixels", 2 * (edge[0] - CAM.cx), 2 * 697.5 * 0.14049 * (1 - 0.04 * 0.14049**2) / np.sqrt(2), 0.02)
    print(f"  second radius {R2[0]:.2f} px; points of the square {np.ptp(dots[:, 0]) / 20:.2f} px apart; own pixel of both wall points covered: {[bool(z[v_, u_] < 6) for u_, v_ in px[-2:]]}; removed: {gone.tolist()}")
    if gone.tolist() != [True, False]:
        raise SystemExit("discs: the rule does not decide as the drawing says")
    return fig


def between():
    """Range along one image column between two returns 40 pixels apart: flat ground, and a depth edge."""
    angle = lambda row: np.arctan2(*CAM.unproject(np.c_[np.full(np.size(row), CAM.cx), np.atleast_1d(row)]).T[1:])      # below the axis
    ground = lambda row: 1.5 / np.sin(angle(row)); edge = 532.5
    front = lambda row: np.where(np.atleast_1d(row) < edge, 12.0, 5.0) / np.cos(angle(row))
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 4.0), layout="constrained"); print("between")
    known("range of flat ground at row 650, m", ground(650)[0], 1.5 / np.sin(110 / 697.6 * (1 + 0.04 * (110 / 697.6)**2)), 0.002)
    for a, title, true, r0 in ((ax[0], "Flat ground, 1.5 m below the camera", ground, 650), (ax[1], "Top edge of a wall, a building behind it", front, 520)):
        r1 = r0 + 40; row = np.arange(r0, r1 + 1); t = true(row); near = np.where(row - r0 <= 20, t[0], t[-1]); line = np.interp(row, [r0, r1], [t[0], t[-1]])
        wide = np.linspace(r0 - 8, r1 + 8, 1121); mid = np.array([r0, r0 + 20, r0 + 20, r1])
        a.plot(wide, true(wide), color=SOFT, lw=5, alpha=0.8, solid_capstyle="butt", label="true range")
        a.plot(mid, [t[0], t[0], t[-1], t[-1]], "--", color=WRONG, lw=1.8, label="nearest"); a.plot([r0, r1], [t[0], t[-1]], "-", color=KEPT, lw=1.8, label="linear")
        a.plot([r0, r1], [t[0], t[-1]], "o", ms=8, color=INK, label="return"); a.set_title(title); a.set(xlabel="image row (pixels, downwards)", ylabel="range (m)")
        e, l = np.abs(near - t), np.abs(line - t)
        print(f"  {title}: returns {t[0]:.2f} m at row {r0}, {t[-1]:.2f} m at row {r1}; largest error nearest {e.max():.2f} m at row {row[e.argmax()]}, linear {l.max():.2f} m at row {row[l.argmax()]};"
              f" linear more than 0.2 m from both ranges at {int(((np.abs(line - t[0]) > .2) & (np.abs(line - t[-1]) > .2)).sum())} of 39 rows between; nearest wrong by over 0.2 m at {int((e > .2).sum())}")
        a.spines[["top", "right"]].set_visible(False); a.grid(alpha=0.3)
    a = ax[0]; a.legend(loc="upper right", frameon=False); a = ax[1]; a.set_ylim(3.5, 13.8)
    a.text(549, 9.4, "ranges on\nneither surface", color=INK, ha="left", va="center"); a.annotate("", (541.5, 8.5), (548.5, 9.2), arrowprops=dict(arrowstyle="->", color=INK, lw=0.9, shrinkA=0, shrinkB=0))
    a.text(511.5, 13.0, "building", color=INK); a.text(568, 4.1, "wall", color=INK, ha="right")
    return fig


ALT = dict(
    gaps=("Two sketches of 4 by 4 pixel cells. From above, the borders of six cells fan out from the camera. A surface at 5 m has a point every 5 cm, and some cells hold none of them; in those cells the points of the wall at 10 m are kept although the surface hides them. "
          "From the side, one cell meets flat ground between 9.56 and 10.00 m. The points up to 0.20 m behind the nearest one are kept, the points further back are removed."),
    discs=("Three views of the corner of a square in the image. First, discs around the square's points overlap without a hole and reach past its outline by the radius rho. Second, a circle around a wall point behind the square lies entirely on the discs, and the point is removed. "
           "Third, a wall point just outside the outline lies on the discs too, but part of the circle around it does not, and the point is kept."),
    between=("Two plots of range against image row between two returns 40 pixels apart. On flat ground the true range falls along a curve; the nearest return gives two steps and linear interpolation a straight line slightly above the curve. "
             "At the top edge of a wall the true range jumps from 12 to 5 m; the nearest return jumps too, a few rows away, and the straight line passes through all ranges between."))

if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/assets/ch37"
    for draw in (gaps, discs, between):
        name = draw.__name__; print(figures.save(draw(), out / name, f"../assets/ch37/{name}", ALT[name]))
