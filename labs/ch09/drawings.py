"""Draw the rig with its frames, and the error of a rotation that a turn cannot show, for Chapters 4 and 9.

    python labs/ch09/drawings.py

Positions and directions come from recon3d.spires (the dataset's sensor.yaml), the housings are sketched. Writes
docs/assets/ch09/{rig,blind}*.webp and prints the lines for the page.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "docs/tools"))
import figures                                                         # noqa: E402
from recon3d import spires as SP                                       # noqa: E402

INK, LIDAR, CAM, IMU, SOFT = "#4a4741", "#257de0", "#f47230", "#00b894", "#8a8780"
FRAME = {"B": (np.eye(4), INK), "L": (SP.T_BASE_LIDAR, LIDAR), "I": (SP.T_BASE_IMU, IMU)}
FRAME.update({f"C{c}": (SP.T_BASE_LIDAR @ np.linalg.inv(SP.T_CAM_LIDAR[c]), CAM) for c in range(3)})
FROM_ABOVE = (np.array([0, -1.0, 0]), np.array([1.0, 0, 0]))            # right on the page is -y, up is x
FROM_LEFT = (np.array([-1.0, 0, 0]), np.array([0, 0, 1.0]))            # seen from the rig's left: right is -x, up is z


def axes(ax, name, view, length, which="xyz", gap=1.0, sub=None):
    """The axes of one frame that do not point at the viewer, with their names."""
    T, colour = FRAME[name]; T = np.array(T); at = np.array([v @ T[:3, 3] for v in view]) * 100
    for i, letter in enumerate("xyz"):
        d = np.array([v @ T[:3, i] for v in view]) * length
        if letter in which and np.linalg.norm(d) > 0.3 * length:
            ax.annotate("", at + d, at, arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.8, shrinkA=0, shrinkB=0, mutation_scale=11))
            ax.text(*(at + d * (1 + gap / length)), f"${letter}_{{{name if len(name) == 1 else 'C' + name[1]}}}$", color=colour, ha="center", va="center", fontsize=11)
    ax.plot(*at, "o", color=colour, ms=5)
    return at


def rig():
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 4.3), layout="constrained")
    a = ax[0]; a.set_title("from the left side")
    a.add_patch(FancyBboxPatch((-5.2, 1.9), 10.4, 4.6, boxstyle="round,pad=0.1", fc="none", ec=CAM, lw=1)); a.add_patch(FancyBboxPatch((-4.2, 8.6), 8.4, 7.4, boxstyle="round,pad=0.1", fc="none", ec=LIDAR, lw=1))
    axes(a, "B", FROM_LEFT, 6, "x"); axes(a, "L", FROM_LEFT, 6); axes(a, "C0", FROM_LEFT, 4, "z")
    a.plot([8.6, 10.6], [0, 0], color=SOFT, lw=0.8); a.plot([8.6, 10.6], [12.4, 12.4], color=SOFT, lw=0.8); a.annotate("", (9.9, 12.4), (9.9, 0), arrowprops=dict(arrowstyle="<->", color=SOFT, lw=1)); a.text(10.4, 6.6, "12.4 cm", rotation=90, va="center", color=INK)
    a.text(-0.2, 4.2, "cameras, IMU", ha="center", va="center", color=CAM); a.text(-2.1, 9.7, "LiDAR", ha="center", va="center", color=LIDAR); a.text(0, -1.7, "base", ha="center", color=INK); a.set(xlim=(-12, 12.5), ylim=(-3.5, 20.5))
    a = ax[1]; a.set_title("base and LiDAR from above"); axes(a, "B", FROM_ABOVE, 6); axes(a, "L", FROM_ABOVE, 6); a.set(xlim=(-11.5, 11.5), ylim=(-12, 12))
    a = ax[2]; a.set_title("cameras and IMU from above")
    for c in range(3):
        axes(a, f"C{c}", FROM_ABOVE, 4.2, "z", 1.3)
        at = [v @ FRAME[f"C{c}"][0][:3, 3] * 100 for v in FROM_ABOVE]; a.text(at[0] * 0.62, at[1] * 0.62, ("front", "left", "right")[c] if c else "", color=CAM, ha="center", va="bottom")
    a.text(1.6, 4.4, "front", color=CAM)
    axes(a, "I", FROM_ABOVE, 3.4); a.add_patch(Rectangle((-5.9, -5.2), 11.8, 11, fc="none", ec=SOFT, lw=0.8)); a.set(xlim=(-11.5, 11.5), ylim=(-12, 12))
    for a in ax:
        a.set_aspect("equal"); a.axis("off")
    return fig


def blind():
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.6), layout="constrained"); e = np.radians(24)
    turn = np.array([[np.cos(e), np.sin(e)], [-np.sin(e), np.cos(e)]])
    arrow = lambda a, p, q, c, **k: a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=c, lw=2, shrinkA=0, shrinkB=0, mutation_scale=13, **k))
    a = ax[0]; a.set_title("the turn has the same axis as the error"); a.plot([0, 0], [-0.25, 1.35], "--", color=SOFT, lw=1); arrow(a, (0, 0), (0, 1), LIDAR)
    a.text(0.08, 0.55, "the turn $\\mathbf{a}$,\nand $\\mathbf{a}$ rotated by $\\epsilon$", color=LIDAR, va="center"); th = np.linspace(-2.7, 1.9, 80); a.plot(0.2 * np.cos(th), 1.2 + 0.06 * np.sin(th), color=INK, lw=1.5); arrow(a, (0.2 * np.cos(th[-2]), 1.2 + 0.06 * np.sin(th[-2])), (0.2 * np.cos(th[-1] + 0.25), 1.2 + 0.06 * np.sin(th[-1] + 0.25)), INK); a.text(0.3, 1.2, "$\\epsilon$", va="center", color=INK, fontsize=12)
    a = ax[1]; a.set_title("the turn has another axis"); arrow(a, (0, 0.07), (0, 1), LIDAR); q = turn @ [0, 1]; arrow(a, 0.07 * q, q, INK); arrow(a, (0, 1), q, CAM); a.text(-0.08, 0.5, "$\\mathbf{a}$", color=LIDAR, ha="right", fontsize=12); a.text(0.32, 0.45, "$\\mathbf{a}$ rotated by $\\epsilon$", color=INK); a.text(0.26, 1.06, "$\\epsilon\\times\\mathbf{a}$", color=CAM, fontsize=12)
    a.plot(0, 0, "o", ms=15, mfc="none", mec=INK, mew=1.5); a.plot(0, 0, "x", ms=9, color=INK, mew=1.5); a.text(-0.14, 0, "$\\epsilon$", color=INK, ha="right", va="center", fontsize=12)      # an arrow seen from behind: into the page
    for a in ax:
        a.set(xlim=(-0.75, 1.15), ylim=(-0.3, 1.4), aspect="equal"); a.axis("off")
    return fig


ALT_RIG = ("Three sketches of the rig. From the side, the base is at the bottom, the unit with the cameras and the IMU above it and the LiDAR on top, 12.4 cm over the base; the base's x axis points forward and the LiDAR's backward. "
           "From above, the base has x forward and y to the left, and both axes of the LiDAR are opposite to them. The cameras look forward, left and right, and the IMU has x to the left and y backward.")
ALT_BLIND = ("Two sketches. On the left the vector a of a turn stands upright and the error rotates about the same upright axis, so a stays where it is. "
             "On the right the axis of the error, a circle with a cross at the foot of a, points away from the reader. The vector a leans over to the right, and an arrow from its old tip to the new one is marked epsilon cross a.")

if __name__ == "__main__":
    for name, fig, alt in (("rig", rig(), ALT_RIG), ("blind", blind(), ALT_BLIND)):
        print(figures.save(fig, ROOT / f"docs/assets/ch09/{name}", f"../assets/ch09/{name}", alt))
