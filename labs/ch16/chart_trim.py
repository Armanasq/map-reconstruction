"""Figure 16.1: the Poisson mesh of one courtyard corner, as solved and trimmed at 10 cm.

    python labs/ch16/chart_trim.py [MESH.npz]    writes docs/assets/ch16/trim.webp and its dark and phone versions

The square, its 5 cm voxels and the mesh are those of the hands-on page of Chapter 16 (sweeps 3000 to 3199, 20 m, depth 10).
MESH.npz keeps them between two runs. The mesh is drawn from one sample per 2 cm², nearest sample in front, lit from
one side. Prints how much of the mesh lies farther than 10 cm from every point, and where.
"""
import os, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "docs/tools")]
os.environ.setdefault("SPIRES_ROOT", str(ROOT / "data/spires"))
import figures  # noqa: E402
from labs.ch16 import surfaces as M  # noqa: E402

FAR, STONE = np.array([225, 98, 38]), np.array([158, 174, 196])
AZ, EL, PIXEL = 30, 35, 0.045                 # view from this azimuth and height (degrees), metres per pixel
ALT = ("Two oblique views of a mesh of a college courtyard corner with a facade, steps and part of a tall building. In the left view a "
       "smooth orange sheet runs round the edge of the lawn, rises behind the facade to the height of a tall building and fills the archway. "
       "In the right view the orange parts are gone, and only the facade, the ground and the tall building remain, with holes.")


def corner():
    """Voxel points, their sensor positions and the centre of the square, as in Step 1 of the hands-on page."""
    from recon3d import spires as SP
    from labs.ch14.deskew import returns, world
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); sw = SP.Sweeps("kb04"); W, O = [], []
    c = SP.interp(ts, T, [sw.t[3100]])[0][:3, 3]
    for i in range(3000, 3200):
        p, t, _ = returns(sw[i]); w = world(p, t, ts, T, "point"); o = (SP.interp(ts, T, t) @ SP.T_BASE_LIDAR)[:, :3, 3]
        ok = np.isfinite(w[:, 0]) & np.all(np.abs(w[:, :2] - c[:2]) < 10, 1); W.append(w[ok]); O.append(o[ok])
    W, O = np.concatenate(W), np.concatenate(O)
    _, inv, n = np.unique(np.floor(W / 0.05).astype(np.int64), axis=0, return_inverse=True, return_counts=True); inv = inv.ravel()
    mean = lambda X: np.stack([np.bincount(inv, X[:, j]) for j in range(3)], 1) / n[:, None]
    return mean(W), mean(O), c


def picture(X, normal, far):
    """RGBA image of the samples X, the nearest to the viewer on top; orange where far."""
    a, e = np.radians((AZ, EL)); light = np.array([.3, .5, .8]) / np.linalg.norm([.3, .5, .8])
    view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]); right = np.array([-np.sin(a), np.cos(a), 0]); up = np.cross(view, right)
    x = np.floor((X @ right + 18) / PIXEL).astype(int); y = np.floor((25.5 - X @ up) / PIXEL).astype(int); w, h = int(41 / PIXEL), int(41 / PIXEL)
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h); print(f"samples outside the picture: {(~ok).sum()}")
    o = np.nonzero(ok)[0]; o = o[np.argsort(X[o] @ view)]
    im = np.zeros((h, w, 4), np.uint8); shade = .4 + .6 * np.abs(normal[o] @ light)
    im[y[o], x[o], :3] = np.where(far[o, None], FAR, STONE) * shade[:, None]; im[y[o], x[o], 3] = 255
    return im


def main(cache=None):
    if cache and Path(cache).exists():
        z = np.load(cache); P, V, F, c = (z[k] for k in "PVFc")
    else:
        P, O, c = corner(); V, F = M.poisson(P, O)
        if cache:
            np.savez(cache, P=P, V=V, F=F, c=c)
    far = (cKDTree(P).query(V, workers=2)[0] > 0.10)[F].any(1)
    a, b, d = (V[F[:, k]] - c for k in range(3)); n = np.cross(b - a, d - a); area = np.linalg.norm(n, axis=1) / 2; n /= np.maximum(2 * area, 1e-15)[:, None]
    out = np.any(np.abs((a + b + d) / 3)[:, :2] > 10, 1)
    print(f"{len(P):,} voxels, {len(F):,} triangles, {area.sum():.0f} m2; farther than 10 cm from the points {area[far].sum():.0f} m2, of these {area[far & out].sum():.0f} outside the square")
    g = np.random.default_rng(16); t = np.repeat(np.arange(len(F)), np.floor(area / 0.014**2 + g.random(len(F))).astype(int))
    r = g.random((2, len(t))); f = r.sum(0) > 1; r[:, f] = 1 - r[:, f]
    X = a[t] + r[0][:, None] * (b - a)[t] + r[1][:, None] * (d - a)[t]
    plt.rcParams.update({"font.size": 9, "axes.titlelocation": "left", "axes.titlesize": 10})
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 5.1))
    for ax, title, keep in zip(axs, ("As solved", "Trimmed at 10 cm"), (np.ones(len(t), bool), ~far[t])):
        ax.imshow(picture(X[keep], n[t[keep]], far[t[keep]]), interpolation="antialiased"); ax.set_title(title); ax.axis("off")
    print(figures.save(fig, ROOT / "docs/assets/ch16/trim", "../assets/ch16/trim", ALT))


if __name__ == "__main__":
    main(*sys.argv[1:])
