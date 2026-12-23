"""Chapter 27: does the least eigenvalue tell along which direction a registration is loose, and how loose?

    python -W error -m labs.ch27.diag_weakest OUT_JSON [--smoke]
    python -W error -m labs.ch27.diag_weakest OUT_JSON --starts PAIRS_JSON     # the lab's question again, with an error bar

The lab had asked whether pairs with a small eigenvalue fail more often from a wrong start. An eigenvalue describes the
cost at its minimum and says nothing about distant starts. What it does predict is the spread of the end pose: with a
residual sigma and m pairs, sigma sqrt(v' H^-1 v / m) along a direction v, H the information per pair.

Measurement. 120 places on Keble College 04, each sweep registered to the one 10 later from the reference start, 20 nearest
neighbours for the normals. The registration is repeated 12 times with a random half of the points of both sweeps, and the
end poses are compared: their standard deviation along the weakest direction of the translation block and along its
strongest, about the middle of the matched points. Normals are those of the full target, so that only the choice of points varies.
Smoke: 6 places, too few to decide W3, whose interval then spans everything.

Tests, written before the first run (n = 120: a rank correlation of 0.25 is found with 80 % power):
 W1 (known answer, theory) on a synthetic ground and two walls, exact partners, noise of 1 cm: spread over 400 draws along
    the weakest and along the strongest direction within 10 % of the formula
 W2 across directions: the spread is larger along the weakest than along the strongest direction in at least 75 % of the places
 W3 across places: rank correlation between the predicted and the measured spread along the weakest direction, lower limit of
    the 95 % interval (places resampled) above 0
--starts adds to OUT_JSON the lab's own comparison, from its stored trials (runs/ch27/full/pairs.json): failures of point-to-plane
in the quarter of pairs with the smallest translation eigenvalue and in the rest, with places resampled for the interval.
W2 and W3 both hold: the eigenvalue predicts the spread. Only one: said so. Neither: it does not on this walk.
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.stats import spearmanr

from recon3d import spires as SP
from recon3d.cloud import thin
from recon3d.register import icp, normals, plane_system

_G = {}


def _open():
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); _G.update(w=SP.Sweeps("kb04"), ts=ts, T=T)


def predicted(information, centre, rms):
    """Weakest and strongest direction of the translation block and the standard deviation along each, the shift being taken at `centre`."""
    _, V = np.linalg.eigh(information[3:, 3:]); K = np.eye(6); x, y, z = centre; K[3:, :3] = -np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    C = K @ np.linalg.inv(information) @ K.T; return V[:, [0, 2]], [float(rms * np.sqrt(v @ C[3:, 3:] @ v)) for v in (V[:, 0], V[:, 2])]


def by_hand():
    g = np.random.default_rng(1); m = 3000; P = np.c_[g.uniform(-20, 20, m), g.uniform(-10, 10, m), g.uniform(-1, 3, m)]; N = np.zeros((m, 3))
    P[:2000, 2] = -1.5; N[:2000, 2] = 1; P[2000:2800, 1] = 10; N[2000:2800, 1] = 1; P[2800:, 0] = 20; N[2800:, 0] = 1
    _, A = plane_system(P, P, N); V, sd = predicted(A.T @ A, P.mean(0), .01); c = P.mean(0)
    X = np.array([-np.linalg.solve(A.T @ A, A.T @ g.normal(0, .01, m)) for _ in range(400)]); at = X[:, 3:] + np.cross(X[:, :3], c)
    return [float(np.std(at @ V[:, k]) / sd[k]) for k in (0, 1)]


def place(i):
    P, Gs = SP.sweep_in_lidar_frame(_G["w"], i, _G["ts"], _G["T"]); Q, Gt = SP.sweep_in_lidar_frame(_G["w"], i + 10, _G["ts"], _G["T"])
    if P is None or Q is None:
        return None
    P, Q, g = thin(P), thin(Q), np.random.default_rng(2730 + i); N = normals(Q); ref = np.linalg.inv(Gt) @ Gs
    f = icp(P, Q, ref, target_normals=N, iterations=100); V, sd = predicted(f.information, f.centre, f.rms); c = np.linalg.inv(f.T) @ np.r_[f.centre, 1]; at = []
    for _ in range(12):
        a, b = g.random(len(P)) < .5, g.random(len(Q)) < .5
        at.append((icp(P[a], Q[b], f.T, target_normals=N[b], iterations=100).T @ c)[:3])
    s = np.std(np.array(at) @ V, axis=0, ddof=1)
    return dict(i=int(i), eigenvalue=f.weakest, predicted_m=sd, spread_m=s.tolist())


def starts(stored):
    rows = [r for r in json.loads(Path(stored).read_text()) if r]; e = np.array([r["min_eig_translation"] for r in rows]); at = np.array([r["i"] for r in rows]); weak = e <= np.quantile(e, .25)
    f = np.array([np.mean([not t[6] for t in r["trials"] if t[0] == "p2l" and t[2] > 0]) for r in rows]); g = np.random.default_rng(0); where = {i: np.flatnonzero(at == i) for i in np.unique(at)}; d = []
    for _ in range(4000):
        j = np.concatenate([where[i] for i in g.choice(list(where), len(where))]); d.append(f[j][weak[j]].mean() - f[j][~weak[j]].mean())
    return dict(pairs=len(rows), places=len(where), failed_weak_quarter=float(f[weak].mean()), failed_rest=float(f[~weak].mean()), difference_95=np.percentile(d, [2.5, 97.5]).round(4).tolist())


if __name__ == "__main__":
    if "--starts" in sys.argv:
        res = json.loads(Path(sys.argv[1]).read_text()); res["starts"] = starts(sys.argv[-1]); print(res["starts"]); Path(sys.argv[1]).write_text(json.dumps(res, indent=1)); sys.exit()
    at = np.linspace(200, len(SP.Sweeps("kb04")) - 300, 120).astype(int); w1 = by_hand()
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2")), initializer=_open) as pool:
        rows = [r for r in pool.map(place, at[::20] if "--smoke" in sys.argv else at) if r is not None]
    p, s, e = np.array([r["predicted_m"] for r in rows]), np.array([r["spread_m"] for r in rows]), np.array([r["eigenvalue"] for r in rows]); g = np.random.default_rng(0)
    rank = lambda a, b: float(spearmanr(a, b)[0]); J = [g.integers(0, len(p), len(p)) for _ in range(4000)]
    ci = lambda a, b: np.nanpercentile([spearmanr(a[j], b[j])[0] for j in J if len(set(j)) > 2], [2.5, 97.5]).round(3).tolist()
    share = float(np.mean(s[:, 0] > s[:, 1])); c3 = ci(p[:, 0], s[:, 0])
    res = dict(places=len(rows), by_hand_ratio=w1, median_spread_mm=dict(weakest=float(np.median(s[:, 0]) * 1e3), strongest=float(np.median(s[:, 1]) * 1e3)), median_predicted_mm=(np.median(p, 0) * 1e3).tolist(),
               eigenvalue_range=[float(e.min()), float(np.median(e)), float(e.max())], share_weakest_larger=share, ratio_weakest_over_strongest=float(np.median(s[:, 0] / s[:, 1])), ratio_predicted=float(np.median(p[:, 0] / p[:, 1])),
               rank_predicted_measured=[rank(p[:, 0], s[:, 0]), *c3], rank_eigenvalue_measured=[rank(e, s[:, 0]), *ci(e, s[:, 0])],
               checks=dict(W1=bool(max(abs(np.array(w1) - 1)) < .1), W2=share >= .75, W3=c3[0] > 0), rows=rows)
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True); Path(sys.argv[1]).write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
