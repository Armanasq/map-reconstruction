"""Chapter 15, far returns judged from their own beams: the redo of far.py after K2 failed twice.

    python -m labs.ch15.far_returns RUNS_DIR [--smoke]

far.py judged a far point from the nearest point of the walked path, because the voxel map keeps neither the beam nor
the time of a return. Its cause tests showed that the nearest position is not where the LiDAR saw most of these points
from (labs/ch15/diag_k2.py), and K2 failed twice. This lab goes back to the raw returns, where each one has its own
time, sensor origin and echo (Chapter 14's sweep_grid), and asks the same question with the true beam.

Returns: every 100th covered sweep, 1-60 m, both echoes of each firing kept with their order (first and last, Chapter 6,
F4). A firing is "split" when its two echoes differ in range by more than 10 cm. A return is far when it lies more than
20 cm from the survey. A far return is "behind" when the segment from 1 m after its own sensor origin to 0.3 m before it
passes within 3 cm of a survey point, sampled every 2 cm (far.classify, unchanged).

Checks, written before running:
 K2 (unchanged from far.py) for six random "behind" returns, the projected point in the camera image nearest the
    return's time falls on a window, door, archway or other opening in at least four. Judged by eye, recorded with the
    crops
 E1 (from Yun and Sim, 2018, Sec. 1: a pulse that meets glass gives an echo on the glass and further echoes through or
    reflected by it) if "behind" returns are measured through or off glass, the last echo of a split firing is
    over-represented among them: its share among "behind" returns is at least twice its share among all returns
 E0 (accounting) before the range limits, the returns kept equal the single echoes, plus one per identical pair, plus
    two per split pair
SMOKE (--smoke): 5 sweeps, crops still made. Full: every 100th covered sweep.
Writes far_returns.json and crops/*.png.
"""
import json, shutil, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord
import labs.ch15.accumulate as A
from labs.ch15.far import classify
from labs.ch14.deskew import sweep_grid


def returns_of(i):
    """World point, origin, echo index, split flag and range of every return of sweep i (1-60 m), identical copies once."""
    g = sweep_grid(A.SW[i], A.TS, A.TT); r = g["range"]; occ = np.isfinite(r)
    split2 = occ[..., 0] & occ[..., 1] & (np.abs(r[..., 1] - r[..., 0]) > 0.10)
    ident = occ[..., 0] & occ[..., 1] & ~split2
    keep = occ.copy(); keep[..., 1] &= ~ident                               # an identical pair counts once
    ring, col, e = np.nonzero(keep); n_all = len(ring)
    rr = r[ring, col, e]; ok = (rr >= 1) & (rr <= 60) & np.isfinite(g["point"][ring, col, e, 0])
    ring, col, e, rr = ring[ok], col[ok], e[ok], rr[ok]
    return dict(p=g["point"][ring, col, e], o=g["origin"][ring, col], echo=e, split=split2[ring, col], r=rr,
                n_all=n_all, n_single=int((occ[..., 0] ^ occ[..., 1]).sum()), n_ident=int(ident.sum()), n_split=int(split2.sum()))


def main(runs, smoke):
    runs = Path(runs); out = runs / "ch15/far_returns" / ("smoke" if smoke else "full"); A.init()
    cov = np.nonzero(np.isfinite(S.interp(A.TS, A.TT, A.SW.t)[:, 0, 0]) & np.isfinite(S.interp(A.TS, A.TT, A.SW.t + 0.11)[:, 0, 0]))[0]
    idx = cov[::100][:5] if smoke else cov[::100]
    with RunRecord(out, dict(smoke=smoke, sweeps=len(idx), every=100, split_m=0.10, far_m=0.20), [S.tls_path("kb04"), S.seq_dir("kb04") / "raw/lidar-clouds.zip"]) as rec:
        shutil.rmtree(out / "crops", ignore_errors=True)
        G = xyz(read_pcd(S.tls_path("kb04"))).astype(np.float64); tree = cKDTree(G)
        R = {k: [] for k in ("p", "o", "echo", "split", "sweep")}; acc = dict(single=0, identical=0, split=0, kept_before_range=0, returns=0)
        for i in idx:
            x = returns_of(int(i))
            for k in ("p", "o", "echo", "split"):
                R[k].append(x[k])
            R["sweep"].append(np.full(len(x["p"]), int(i))); acc["single"] += x["n_single"]; acc["identical"] += x["n_ident"]; acc["split"] += x["n_split"]; acc["kept_before_range"] += x["n_all"]
        R = {k: np.concatenate(v) for k, v in R.items()}; n = len(R["p"]); acc["returns"] = n
        res = dict(E0=dict(acc, PASS=bool(acc["kept_before_range"] == acc["single"] + acc["identical"] + 2 * acc["split"])))
        d = tree.query(R["p"], workers=-1)[0]; far = d > 0.20
        fi = np.nonzero(far)[0]; behind = np.zeros(n, bool); behind[fi] = classify(R["p"][fi], R["o"][fi], tree)
        last_split = R["split"] & (R["echo"] == 1)
        res["counts"] = dict(returns=n, far=int(far.sum()), far_share=float(far.mean()), behind=int(behind.sum()),
                             behind_share_of_far=float(behind[far].mean()))
        share_all = float(last_split.mean()); share_b = float(last_split[behind].mean()) if behind.any() else float("nan")
        res["E1"] = dict(last_split_share_all=share_all, last_split_share_behind=share_b,
                         last_split_share_far_in_front=float(last_split[far & ~behind].mean()), ratio=share_b / share_all)
        res["E1"]["PASS"] = bool(share_b >= 2 * share_all)
        rng = np.random.default_rng(15); pick = rng.choice(np.nonzero(behind)[0], min(6, int(behind.sum())), replace=False)
        g = [dict(rank=f"behind{k + 1}", centroid=R["p"][i].tolist(), extent_m=[0.5, 0.5, 0.5], mid_sweep=int(R["sweep"][i])) for k, i in enumerate(pick)]
        res["crops"] = A.crops(g, out / "crops", 0.0)
        for c, i in zip(res["crops"], pick):
            c.update(echo=int(R["echo"][i]), split=bool(R["split"][i]), distance_to_survey_m=float(d[i]))
        (out / "far_returns.json").write_text(json.dumps(res, indent=1)); rec.extra["E1"] = res["E1"]["PASS"]
    print(json.dumps({k: v for k, v in res.items() if k != "crops"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
