"""Cause test for the single sweeps that read about 14 cm from the survey near sweep 5029 of Keble College 04.

    python -W error -m labs.ch01.diag_sweep5029 OUT_DIR [--smoke]

Statistic: build_data.py's S3 for one sweep, the median distance from its de-skewed returns at 2 to 10 m to the nearest
survey point. A first form of this test (outside the repository, against the survey thinned to 4 cm) left the cause open:
68 % of the returns of sweep 5029 lay nearest to thinly covered survey, but the well covered ones still read 4.1 cm. Here
every distance is to the full 1 cm survey, and the neighbours 4990 to 5070 are measured too (every 5th, and 5029).
Coverage keeps the first form's definition: a return is well covered if its nearest survey point has at least 20 points of
the survey thinned to one per 4 cm voxel within 15 cm (a full plane has about 44).

Bookkeeping, or nothing below is used: the median of sweeps 4670, 5029 and 5388 equals stats.json's S3_per_sweep_median_cm
(2.190, 13.488, 2.092) within 0.01 cm.
Rules, written before the run:
 H_cov   the survey has a hole there. Supported if in sweep 5029 the well covered returns have a median below 3 cm and the
         thin share is at least twice that of 4670 and 5388 (the first form's rule, unchanged).
 H_pose  the sweep is misplaced. Supported if a rigid point-to-plane fit of the sweep to the survey (planar survey patches
         only, 30 steps) brings its median below 3 cm.
 H_rough the well covered returns that are off lie on survey patches that are not surfaces (foliage), where the nearest
         point says little. Supported if, among the well covered returns of 5029, those on planar patches (standard
         deviation across the patch below 1 cm, 32 neighbours within 25 cm) have a median below 3 cm and the rest one at
         least twice as large.
 H_place it is the place and not one sweep: supported if over the neighbours the rank correlation between a sweep's median
         and its thin share is at least 0.8. (One walk through one place: this describes, it does not prove a cause.)
Predictions: H_pose refuted, H_place supported, H_cov refuted again by the 3 cm rule, H_rough supported.
Smoke run: bookkeeping holds; H_cov, H_pose and H_rough all not supported for 5029 (well covered 3.81 cm, on planar patches 3.40;
the fit gives 13.84 cm). Its returns more than 1 m below the sensor read 44.5 cm, around the walker, against 2.2 cm in the
controls. The coverage count above looks at the survey point a return is matched to: over a hole that point is the hole's
rim, which can have its 20 neighbours. So one more test, on the return's own ray, added before the full run:
 H_hole  the survey has no surface where the ray ends. A return is unseen by the survey if no survey point lies within 10 cm
         of its ray between 1 m before and 1 m behind the return (a misplaced or biased return would still find its surface).
         Supported if at least 50 % of the returns of 5029 are unseen and at most 10 % in 4670 and 5388, and the seen
         returns of 5029 have a median below 3 cm. The whole explanation needs all three.
 H_hole over the neighbours: described by the rank correlation of a sweep's median with its unseen share.
Described only: medians by height, and the returns per 1 m cell that make up the excess.
SMOKE (--smoke): sweeps 4670, 5029 and 5388 only, bookkeeping included.
"""
import json, os, sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

from recon3d import geom, spires as S
from recon3d.pcd import read_pcd
from recon3d.runrec import RunRecord

CONTROL, NAMED = (4670, 5388), 5029


def crop(lo, hi):
    """Survey points in a box, read in pieces; and the same thinned to the first point of each 4 cm voxel."""
    a = read_pcd(S.tls_path("kb04")); out = []
    for s in range(0, len(a), 4_000_000):
        q = np.asarray(a[s:s + 4_000_000]); p = np.c_[q["x"], q["y"], q["z"]].astype(float); out.append(p[np.all((p >= lo) & (p <= hi), 1)])
    p = np.concatenate(out); return p, p[np.sort(np.unique(np.floor(p / 0.04).astype(np.int64), axis=0, return_index=True)[1])]


def fit(q, o, tree, med0):
    """Rigid point-to-plane fit of the returns q (sensor at o) to the survey: median distance after it, and the mean shift."""
    s = np.asarray(tree.data); p = q.copy()
    for _ in range(30):
        e, j = tree.query(q, workers=4); u, inv = np.unique(j, return_inverse=True); lam, n, _ = geom.local_pca(s[u], tree); n = n[inv]
        k = (e < 0.5) & (np.sqrt(lam[inv, 2]) < 0.01); r = np.einsum("ij,ij->i", q - s[j], n); k &= np.abs(r) < max(0.03, 3 * 1.4826 * np.median(np.abs(r[k])))
        dx = np.linalg.lstsq(np.c_[np.cross(q - o, n), n][k], -r[k], rcond=None)[0]; q = (Rotation.from_rotvec(dx[:3]).as_matrix() @ (q - o).T).T + o + dx[3:]
        if np.abs(dx).max() < 1e-6:
            break
    return dict(before_cm=med0, after_cm=float(100 * np.median(tree.query(q, workers=4)[0])), mean_shift_cm=float(100 * np.linalg.norm((q - p).mean(0))))


def unseen(p, o, tree, side=0.10, reach=1.0, step=0.10):
    """True where no survey point lies within `side` of the ray through a return, from `reach` before it to `reach` behind."""
    u = p - o; u /= np.linalg.norm(u, axis=1)[:, None]; hit = np.zeros(len(p), bool)
    for a in np.arange(-reach, reach + 1e-9, step):                  # pieces of the cylinder, each inside one ball
        k = np.nonzero(~hit)[0]; q = p[k] + a * u[k]; near = tree.query_ball_point(q, np.hypot(side, step / 2), workers=4)
        n = np.array([len(v) for v in near]); own = np.repeat(np.arange(len(k)), n)
        if n.sum():
            v = np.asarray(tree.data)[np.concatenate([np.asarray(x, int) for x in near if len(x)])] - q[own]; t = np.einsum("ij,ij->i", v, u[k][own]); lat = np.linalg.norm(v - t[:, None] * u[k][own], axis=1)
            hit[k[np.unique(own[(lat <= side) & (np.abs(t) <= step / 2 + 1e-9)])]] = True
    return ~hit


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True); tj = S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"
    sw = S.Sweeps("kb04"); ts, T = S.tum(tj); near = sorted(set(range(4990, 5071, 5)) | {NAMED}); groups = [[4670], [5388], [NAMED] if smoke else near]; rows = {}
    ref = json.loads((Path(__file__).resolve().parents[2] / "results/ch01/stats.json").read_text()); ref = dict(zip(ref["S3_sweeps"], ref["S3_per_sweep_median_cm"])); med = lambda v: float(100 * np.median(v)) if len(v) else None
    with RunRecord(out, dict(smoke=smoke, sweeps=sum(groups, [])), [S.tls_path("kb04"), tj]):
        for g in groups:
            D = {i: S.deskew((a := sw[i])[~S.dual_duplicate_mask(a)], ts, T) for i in g}; D = {i: (d["p"][(d["r"] >= 2) & (d["r"] <= 10)], d["o"].mean(0)) for i, d in D.items()}
            P = np.vstack([p for p, _ in D.values()]); full, thin = crop(P.min(0) - 2, P.max(0) + 2); tf, tt = cKDTree(full), cKDTree(thin); print(g[0], "survey points", len(full), "thinned", len(thin), flush=True)
            for i, (p, o) in D.items():
                e, j = tf.query(p, distance_upper_bound=2.0, workers=4); ok = np.isfinite(e); p, e, j = p[ok], e[ok], j[ok]
                u, inv = np.unique(j, return_inverse=True); well = (tt.query_ball_point(full[u], 0.15, return_length=True, workers=4) >= 20)[inv]; lam, _, _ = geom.local_pca(full[u], tf); flat = (np.sqrt(lam[:, 2]) < 0.01)[inv]
                un = unseen(p, o, tt)
                h = p[:, 2] - o[2]; c, w = np.unique(np.floor(p[e > 0.1] - o).astype(int), axis=0, return_counts=True); w_ = np.argsort(-w)[:8]
                rows[i] = dict(returns=len(e), median_cm=med(e), thin_share=float((~well).mean()), well_cm=med(e[well]), thin_cm=med(e[~well]), well_flat_cm=med(e[well & flat]), well_rough_cm=med(e[well & ~flat]), well_flat_share=float(flat[well].mean()),
                               unseen_share=float(un.mean()), seen_cm=med(e[~un]), unseen_cm=med(e[un]), unseen_share_below_1m=float(un[h < -1].mean()), seen_below_1m_cm=med(e[~un & (h < -1)]), flat_cm=med(e[flat]), by_height={f"{a:+g} to {b:+g} m": [int(((h >= a) & (h < b)).sum()), med(e[(h >= a) & (h < b)])] for a, b in ((-9, -1), (-1, 0), (0, 1.5), (1.5, 4), (4, 12))},
                               cells_beyond_10cm=[[*c[k].tolist(), int(w[k])] for k in w_], beyond_10cm=int(w.sum()), sensor=o.tolist())
                if i in (*CONTROL, NAMED):
                    rows[i]["fit"] = fit(p, o, tf, rows[i]["median_cm"])
                print(i, {k: v for k, v in rows[i].items() if k not in ("by_height", "cells_beyond_10cm", "sensor")}, flush=True)
        a = rows[NAMED]; res = dict(sweeps=rows, bookkeeping_cm={i: [rows[i]["median_cm"], ref[i]] for i in (*CONTROL, NAMED)}); res["bookkeeping_PASS"] = all(abs(x - y) <= 0.01 for x, y in res["bookkeeping_cm"].values())
        res["H_cov"] = bool(a["well_cm"] < 3 and a["thin_share"] >= 2 * max(rows[i]["thin_share"] for i in CONTROL)); res["H_pose"] = bool(a["fit"]["after_cm"] < 3)
        res["H_rough"] = bool(a["well_flat_cm"] is not None and a["well_flat_cm"] < 3 and a["well_rough_cm"] >= 2 * a["well_flat_cm"])
        res["H_hole"] = bool(a["unseen_share"] >= 0.5 and max(rows[i]["unseen_share"] for i in CONTROL) <= 0.1 and a["seen_cm"] < 3)
        if not smoke:
            res["hole_rank_correlation"] = float(spearmanr([rows[i]["median_cm"] for i in near], [rows[i]["unseen_share"] for i in near])[0])
            rho = float(spearmanr([rows[i]["median_cm"] for i in near], [rows[i]["thin_share"] for i in near])[0]); res.update(H_place_rank_correlation=rho, H_place=bool(rho >= 0.8), neighbours_over_10cm=[i for i in near if rows[i]["median_cm"] > 10])
        (out / "diag_sweep5029.json").write_text(json.dumps(res, indent=1)); print({k: v for k, v in res.items() if k != "sweeps"}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
