"""Chapter 9: does the ignored firing delay (diag_groups.py) blur the maps of this course? The survey judges; nothing is fitted to it.

    WORKERS=n python -W error -m labs.ch09.diag_map OUT_JSON [N_SWEEPS]

Every k-th sweep is de-skewed with the reference trajectory in three versions: as recorded; with the head's turn added to each azimuth
(turned() of diag_groups.py); and with that turn minus its mean over the lasers. The third is the fair one here: the reference
trajectory was itself made by registering recorded clouds to the survey, so an azimuth error common to all lasers is already inside it as a
yaw, and only the differences between lasers can show. Measured: distance to the nearest survey point (4 cm voxels, planar points of Chapter 5),
returns at 5 to 30 m that hit the surface at 30 to 75 deg from its normal, on surfaces with a horizontal normal (walls), where an azimuth
error moves the point off the wall. Signed along the normal, per laser group; robust spread and median.

Rule, written before running: the recorded azimuths blur the map if, with the centred correction, the median |distance| of the top group
(lasers 49 to 64) falls by at least 5 % and no group rises by more than 2 %. Refuted if the top group changes by less than 2 % or rises. Else undecided.
History: the first smoke run stopped on the lowest lasers, which never reach a wall beyond 5 m. A group with fewer than 500 returns is left out.
Result: refuted (top group +16 %). The returns were matched to the survey in the recorded version, which could favour it, so the turn is also
added by -1, -0.5, 0.5 and 1 times (centred). Rule: if the recorded azimuths are right the best multiple lies within 0.25 of 0; if the delay was
ignored, within 0.25 of 1.
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import geom, spires as SP
from labs.ch06.firing import DT
from labs.ch09.diag_groups import RATE

Q = {}
VERSIONS = dict(recorded=0.0, turned=1.0, centred=1.0, minus1=-1.0, minus_half=-0.5, half=0.5)        # the last three: also centred


def start(files):
    t = np.load(files[0]); lab = np.load(files[1])["label"]; Q.update(off=t["offset"].astype(float), x=t["xyz"].astype(float), planar=lab == 1); Q["tree"] = cKDTree(Q["x"])
    Q["S"] = SP.Sweeps("kb04"); Q["T"] = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")


def sweep(i):
    a = Q["S"][i]; out = {}; keep = None
    for v, q in VERSIONS.items():
        b = a.copy(); d = np.radians(q * RATE * (DT[b["ring"]] - (DT[0] if v == "turned" else DT.mean())) * 1e-6); c, s = np.cos(d), np.sin(d); x, y = a["x"].astype(float), a["y"].astype(float)
        b["x"], b["y"] = c * x - s * y, s * x + c * y; D = SP.deskew(b, *Q["T"])
        if len(D["p"]) == 0:
            return None
        p, o = D["p"] - Q["off"], D["o"] - Q["off"]
        if keep is None:                                                          # the same returns, walls and normals for all versions
            dist, j = Q["tree"].query(p, distance_upper_bound=0.3); ok = np.isfinite(dist); ok[ok] &= Q["planar"][j[ok]]; k = np.nonzero(ok & (D["r"] >= 5) & (D["r"] < 30))[0]; k = k[::7]
            if len(k) < 50:
                return None
            n = geom.local_pca(Q["x"][j[k]], Q["tree"])[1]; u = (p[k] - o[k]) / np.linalg.norm(p[k] - o[k], axis=1)[:, None]; n *= -np.sign((n * u).sum(1))[:, None]
            inc = np.degrees(np.arccos(np.clip(np.abs((n * u).sum(1)), 0, 1))); w = (np.abs(n[:, 2]) < 0.2) & (inc > 30) & (inc < 75); keep = k[w], Q["x"][j[k]][w], n[w], np.asarray(D["ring"])[k][w].astype(int)
        k, q0, n, ring = keep; out[v] = ((p[k] - q0) * n).sum(1)
    return ring, out


def main(out, N):
    files = [os.environ.get("CH01_TLS", "runs/ch01/tls.npz"), "results/ch05/classify/full/labels.npz"]; S = SP.Sweeps("kb04"); idx = np.linspace(200, len(S) - 200, N).astype(int)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "6")), initializer=start, initargs=(files,)) as p:
        got = [g for g in p.map(sweep, idx) if g is not None]
    ring = np.concatenate([g[0] for g in got]); d = {v: np.concatenate([g[1][v] for g in got]) for v in VERSIONS}; res = dict(sweeps=len(got), returns=len(ring), groups={})
    for g in range(4):
        m = ring // 16 == g
        if m.sum() < 500:
            print(g, int(m.sum()), "returns: too few"); continue
        res["groups"][f"lasers {16 * g + 1}-{16 * g + 16}"] = dict(returns=int(m.sum()), **{v: dict(median_abs_mm=float(1e3 * np.median(np.abs(d[v][m]))), mean_abs_mm=float(1e3 * np.abs(d[v][m]).mean())) for v in VERSIONS})
        print(g, res["groups"][f"lasers {16 * g + 1}-{16 * g + 16}"])
    ch = [x["centred"]["median_abs_mm"] / x["recorded"]["median_abs_mm"] - 1 for x in res["groups"].values()]; assert "lasers 49-64" in res["groups"]; res["change_centred"] = ch
    res["verdict"] = "blurs the map" if ch[-1] <= -0.05 and max(ch) <= 0.02 else "refuted" if ch[-1] > -0.02 else "undecided"
    q = np.array([-1, -0.5, 0, 0.5, 1]); names = ("minus1", "minus_half", "recorded", "half", "centred"); both = ring >= 32; far = {v: np.abs(d[v][both]) for v in names}
    y = np.array([np.median(far[v]) for v in names]) * 1e3; c2, c1, _ = np.polyfit(q, y, 2); res["scan_lasers_33_64"] = dict(q=q.tolist(), median_abs_mm=y.tolist(), best_q=float(-c1 / (2 * c2)))
    print("lasers 33-64, share of the turn added:", dict(zip(q.tolist(), y.round(2).tolist())), "best", round(-c1 / (2 * c2), 3))
    Path(out).write_text(json.dumps(res, indent=1)); print([f"{x:+.1%}" for x in ch], res["verdict"])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300)
