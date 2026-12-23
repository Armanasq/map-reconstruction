"""How often does a smooth surface return nothing (Section 22.5), and are neighbouring firings lost independently (22.9)?

    python -W error -m labs.ch22.detection OUT.json [--smoke]

Every 20th sweep (smoke: every 200th). A place counts if the neighbouring firings agree within 10 cm in range and are similar
in intensity. Returns nearer than 1 m come from the rig that carries the sensor, not from the scene. The first version of both
sections kept them: they were 83 to 89 % of the firings at intensities from 5 to 22 and shaped both results. All numbers are given
for the scene (beyond 1 m), and for comparison with the rig in.

Independence, rule written before the run: beyond 1 m, summed over the intensities, two neighbours are lost together more than
twice as often as independent losses allow, with a p-value below 0.01. The expected number is formed within ring and
range band and then added up, because rings and distances with different losses, mixed together, also produce an excess.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import optimize, stats
from recon3d import spires as SP
from recon3d.firing import firings, flanked

NEAR, BANDS = 1.0, np.array([1, 5, 10, 20, 300.0])
EDGES, EDGES2 = np.array([5, 10, 12, 15, 18, 22, 30, 50, 100, 256]), np.array([10, 12, 15, 18, 22, 30, 50, 100])


def missing(level, q):
    threshold, spread, lost = np.exp(q)
    return np.clip(1 - (1 - lost) * stats.norm.cdf((np.log(level) - np.log(threshold)) / spread), 1e-12, 1)


def curve(level, empty):
    x, k = level[level < 50], empty[level < 50]
    best = optimize.minimize(lambda q: -np.sum(np.where(k, np.log(missing(x, q)), np.log1p(-missing(x, q)))), np.log([6, 0.5, 1e-3]), method="Nelder-Mead")
    return dict(zip(("threshold", "width", "lost"), np.exp(best.x).tolist()))


def table(level, empty):
    w = np.digitize(level, EDGES) - 1; ok = (w >= 0) & (w < len(EDGES) - 1); w, empty = w[ok], empty[ok]; m = len(EDGES) - 1
    return dict(firings=np.bincount(w, minlength=m).tolist(), empty=np.bincount(w, empty, m).astype(int).tolist())


def together(level, a, b, ring, dist):
    """Per intensity bin: pairs, share missed, both missed, expected when pooled, and expected within ring and range band.
    Within a group the double misses of independent firings follow the hypergeometric distribution; their sum is exact."""
    rows, total = [], np.ones(1)
    for lo, hi in zip(EDGES2[:-1], EDGES2[1:]):
        m = (level >= lo) & (level < hi); n = int(m.sum())
        if not n:
            continue
        x, y = a[m], b[m]; key = np.unique(ring[m] * 10 + np.digitize(dist[m], BANDS), return_inverse=True)[1].ravel()
        count, kx, ky = np.bincount(key), np.bincount(key, x).astype(int), np.bincount(key, y).astype(int)
        for c, q, r in zip(count, kx, ky):
            if q and r:
                total = np.convolve(total, stats.hypergeom.pmf(np.arange(min(q, r) + 1), c, q, r))
        rows.append(dict(bin=[int(lo), int(hi)], pairs=n, missed=float((x.mean() + y.mean()) / 2), both=int((x & y).sum()),
                         expected_pooled=float(x.sum() * y.sum() / n), expected=float((kx * ky / count).sum())))
    both, e = sum(r["both"] for r in rows), sum(r["expected"] for r in rows)
    return dict(bins=rows, both=both, expected=e, ratio=both / e, p=float(total[both:].sum()))


def main(path, step):
    sweeps = SP.Sweeps("kb04"); one, two = [], []
    for i in range(0, 6820, step):
        near, far, near_i, _ = firings(sweeps[i]); ring = np.broadcast_to(np.arange(len(near))[:, None], near.shape)
        before, after, i0, i1 = flanked(near, far, near_i); level = (i0 + i1) / 2
        use = (np.abs(after - before) < 0.10) & (np.abs(i1 - i0) < 0.3 * level)
        one.append(np.c_[level[use], (before + after)[use] / 2, np.isnan(near[use])])
        side = [np.roll(x, -j, axis=1) for x in (near, near_i, far - near < 0.02) for j in (-2, -1, 2, 3)]
        r, light, single = np.stack(side[:4]), np.stack(side[4:8]), np.logical_and.reduce(side[8:]); r, light = r[:, single], light[:, single]; level = light.mean(0)
        ok = (np.ptp(r, axis=0) < 0.1) & (np.ptp(light, axis=0) < 0.5 * level); gone = np.isnan(near)
        two.append(np.c_[level[ok], gone[single][ok], np.roll(gone, -1, axis=1)[single][ok], ring[single][ok], r.mean(0)[ok]])
    level, dist, empty = np.concatenate(one).T; empty = empty > 0; far = dist > NEAR; L, a, b, ring, D = np.concatenate(two).T; a, b, ring = a > 0, b > 0, ring.astype(int); F = D > NEAR
    out = dict(sweeps=len(range(0, 6820, step)), edges=EDGES.tolist(), firings=len(level), empty=int(empty.sum()), firings_scene=int(far.sum()), empty_scene=int(empty[far].sum()),
               rig=dict(table=table(level[~far], empty[~far]), curve=curve(level[~far], empty[~far]), median_range_m=float(np.median(dist[~far]))),
               scene=dict(table=table(level[far], empty[far]), curve=curve(level[far], empty[far])), all=dict(table=table(level, empty), curve=curve(level, empty)),
               pairs_all=together(L, a, b, ring, D), pairs_scene=together(L[F], a[F], b[F], ring[F], D[F]),
               pairs_1_20m=together(*(x[F & (D < 20)] for x in (L, a, b, ring, D))))
    p = out["pairs_scene"]; out["dependent"] = bool(p["ratio"] > 2 and p["p"] < 0.01)
    Path(path).write_text(json.dumps(out, indent=1)); print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], 200 if "--smoke" in sys.argv else 20)
