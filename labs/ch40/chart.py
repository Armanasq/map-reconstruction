"""Chapter 40: keep the small results of the two whole walks, and draw their maps.

    python -W error -m labs.ch40.chart RUNS_DIR        # RUNS_DIR/{kb04,oq01}/full from labs.ch40.system

Copies what the pages read to results/ch40/system/, writes the sha256 and size of what is too large, and saves the figure of Section 40.3.
"""
import hashlib, json, shutil, sys
from pathlib import Path

import matplotlib; matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "docs/tools")
import figures

SMALL = ("track.npz", "loops.npz", "errors.npz", "result.json", "checks.json", "run.json")
LARGE = ("points.npz", "points_open.npz", "points_reference.npz", "surface.npz")
SITES = dict(kb04="Keble College", oq01="Observatory Quarter")


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as g:
        while b := g.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def relief(P, way, cell=0.2, beyond=25.0, head=2.5):
    """Hill shading of the highest point per cell, at most `head` metres above the nearest part of the walk, so that roofs and crowns do not hide it."""
    from scipy.spatial import cKDTree
    lo, hi = way.min(0)[:2] - beyond, way.max(0)[:2] + beyond; n = np.ceil((hi - lo) / cell).astype(int)
    P = P[np.all((P[:, :2] > lo) & (P[:, :2] < hi), axis=1)]; near = cKDTree(way[::10, :2]).query(P[:, :2])[1]
    P = P[P[:, 2] < way[::10][near, 2] + head]; k = np.minimum(((P[:, :2] - lo) / cell).astype(int), n - 1); z = np.full(n, -np.inf)
    np.maximum.at(z, (k[:, 0], k[:, 1]), P[:, 2]); z[~np.isfinite(z)] = np.nan
    gx, gy = np.gradient(z, cell); shade = (0.6 * -gx + 0.6 * gy + 1) / np.sqrt(gx**2 + gy**2 + 1); return np.clip(shade, 0, 1.3).T, (lo[0], lo[0] + n[0] * cell, lo[1], lo[1] + n[1] * cell)


def main(runs):
    out = Path("results/ch40/system"); fig, ax = plt.subplots(1, 2, figsize=(9, 4.6))
    for a, (q, name) in zip(ax, SITES.items()):
        d, keep = Path(runs) / q / "full", out / q; keep.mkdir(parents=True, exist_ok=True)
        for f in SMALL:
            shutil.copyfile(d / f, keep / f)
        (keep / "ARTEFACTS.json").write_text(json.dumps({f: dict(sha256=sha(d / f), bytes=(d / f).stat().st_size) for f in LARGE}, indent=1))
        X = np.load(d / "loops.npz")["X"]; image, where = relief(np.load(d / "points.npz")["P"], X[:, :3, 3])
        a.imshow(image, origin="lower", extent=where, cmap="gray", vmin=0, vmax=1.3, interpolation="nearest"); a.plot(*X[:, :2, 3].T, color="#f47230", lw=1)
        a.set(xlabel="x (m)", ylabel="y (m)", title=name, aspect="equal"); a.grid(False)
    print(figures.save(fig, "docs/assets/ch40/maps"))


if __name__ == "__main__":
    main(sys.argv[1])
