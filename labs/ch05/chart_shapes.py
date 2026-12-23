"""Section 5.4: four synthetic neighbourhoods of 32 points with their three standard deviations and the label they get.

    python -m labs.ch05.chart_shapes

The surfaces are sampled like the survey: 2,500 points per square metre, 2 mm noise, one point kept in each 4 cm voxel.
"""
import numpy as np
from scipy.spatial import cKDTree
from recon3d import geom
from labs.ch05.classify import DENS, NOISE, voxel_first
from labs.plate import BLUE, GREEN, GREY, INK, ORANGE, plate, plt

g = np.random.default_rng(5)
tube = lambda r: (lambda n: (lambda th: np.c_[r * np.cos(th), r * np.sin(th), g.uniform(-1, 1, n)])(g.uniform(0, 2 * np.pi, n)))(int(DENS * 2 * np.pi * max(r, .02) * 2))
ball = g.normal(size=(int(DENS * 1.2 * 4 * np.pi * .36), 3)); ball *= .6 * g.uniform(0, 1, (len(ball), 1)) ** (1 / 3) / np.linalg.norm(ball, axis=1, keepdims=True)
SHAPES = (("Plane", np.c_[g.uniform(-1, 1, (4 * DENS, 2)), np.zeros(4 * DENS)]), ("Wire", tube(.005)), ("Leaves", ball), ("Cylinder, radius 3 cm", tube(.03)))
view = np.array([[np.cos(.5), np.sin(.5), 0], [-np.sin(.5) * .5, np.cos(.5) * .5, np.sqrt(.75)]])        # orthographic, from 30 degrees above

fig, axs = plt.subplots(2, 2, figsize=(8.2, 5.8))
for ax, (name, p) in zip(axs.flat, SHAPES):
    p = p + g.normal(0, NOISE, p.shape); p = p[voxel_first(p)]; tree = cKDTree(p)
    # the typical neighbourhood: of the points near the middle, the one whose spreads are closest to the median
    mid = np.nonzero(np.linalg.norm(p, axis=1) < .3)[0]; lam, _, n = geom.local_pca(p[mid], tree); s = np.sqrt(lam)
    k = np.abs(np.log(s / np.median(s, 0))).sum(1).argmin(); lab = geom.NAMES[int(geom.label(lam[[k]], n[[k]], .004, .02, .4)[0])]
    d, j = tree.query(p[mid[k]], k=geom.K, distance_upper_bound=geom.RADIUS); q = p[j[np.isfinite(d)]]; c = q.mean(0); q = q - c
    w, V = np.linalg.eigh(np.cov(q.T, bias=True)); w, V = np.sqrt(w[::-1]), V[:, ::-1]
    assert np.allclose(w, s[k], atol=1e-9)
    if name in ("Plane", "Leaves"):                                              # turned so that no bar points at the viewer
        V[:, 2] = np.cross(V[:, 0], V[:, 1]); q = q @ V; V = np.eye(3)
    ax.plot(*(view @ q.T * 100), "o", color=GREY, ms=3.5, alpha=.75, mew=0)
    for a, colour in ((0, BLUE), (1, ORANGE), (2, GREEN)):
        e = view @ (V[:, a] * w[a] * 100); ax.plot([-e[0], e[0]], [-e[1], e[1]], color=colour, lw=3, solid_capstyle="butt")
        ax.text(.7, .62 - .12 * a, f"$s_{a + 1}$ = {w[a] * 100:.1f} cm", color=colour, transform=ax.transAxes, va="center")
    ax.set(xlim=(-17, 33), ylim=(-15.5, 15.5), title=f"{name}, label: {lab}"); ax.set_aspect("equal"); ax.axis("off")
    print(name, len(q), (w * 100).round(2), lab, "median over the shape", (np.median(s, 0) * 100).round(2))
axs[0, 0].plot([-15, -5], [-13, -13], color=INK, lw=1.5); axs[0, 0].text(-10, -12.4, "10 cm", ha="center", va="bottom")
plate(fig, "05-geometry-of-3d-data", "shapes",
      "Four groups of 32 points. The plane has two long bars and one too short to see, the wire one long bar, the leaves three of similar length, and the 3 cm cylinder one long and two short ones.")
