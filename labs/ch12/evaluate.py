"""Chapter 12 lab: the dataset's reconstruction evaluation, reproduced, and tested against shifts with known answers.

    python -m labs.ch12.evaluate OUT_DIR OFFICIAL_REPO [--smoke]

OFFICIAL_REPO is a clone of github.com/ori-drs/oxford_spires_dataset at commit b456e1e; its oxspires_tools/eval.py is
loaded from there, not copied. The map under test: every 10th sweep of Keble College 04, identical dual-return copies
removed, de-skewed with the reference trajectory (returns 1-60 m). The reference: the Keble College survey,
merged-cloud-1cm.pcd. The official preprocessing, from scripts/reconstruction_benchmark/main.py: crop the map to the
survey's axis-aligned box, then voxel-downsample it to 1 cm with Open3D. Its last step, removing map points in the
survey's unknown space, needs an OctoMap built from the individual survey scans, which are not on disk; it is skipped.
main.py calls get_recon_metrics_multi_thresholds, which eval.py at that commit does not define; the lab calls the
functions eval.py does define, get_distances and get_recon_metrics_from_dist, once per threshold (0.03, 0.05, 0.1,
0.2 m, from main.py).

Checks, written before running:
 E0 (second reader) the survey read by recon3d.pcd and by Open3D gives identical coordinates.
 E1 (reproduction) recon3d.metrics gives the official accuracy, completeness, precision, recall and F-score at every
    threshold to within 1e-12.
 G1 (geometry) the map is shifted by 1, 2, 5 and 10 cm along x. For a sample of 1,000,000 map points, the distance
    after a shift d is predicted from the unshifted geometry: with q the nearest survey point, n the survey's normal at
    q (PCA of 20 neighbours), s = n.(p - q) and g^2 = |p - q|^2 - s^2, the prediction is sqrt((s + d n_x)^2 + g^2).
    Predicted and measured precision agree within 0.02 at 5 and 10 cm, for every shift.
Reported: recall against the whole survey, against the survey inside the map's box, and against survey points within
15 m of the trajectory; precision and accuracy with the map downsampled to 1, 2, 5 and 10 cm; the 20 cm shift.
History. The smoke run passed E0 and E1 (difference 0.0) and failed G1: at a 10 cm shift, precision at 5 cm was 0.781
measured and 0.753 predicted. labs/ch12/diag_g1.py tested the cause on the same map. The guess that the plane model
only overstates distances, because a shifted point can find another surface, was wrong: measured distances exceed
the prediction for 43 % of points, and points whose nearest survey point moved more than 15 cm contribute 0.001 of
the 0.027 gap. The gap is the plane model's: 0.021 of it comes from the 34 % of points whose survey neighbourhood
is not planar (smallest eigenvalue share 0.01 or more); on planar neighbourhoods the prediction is low by 0.009,
0.006 of the total. G1 stays as written. The full run fails G1 the same way: 0.653 measured, 0.618 predicted.
Writes evaluate.json. SMOKE (--smoke): 30 sweeps from the middle of the sequence, and 100,000 sample points.
"""
import importlib.util, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.metrics import distances, scores
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord

TH = (0.03, 0.05, 0.1, 0.2)


def sweeps(idx):
    sw = S.Sweeps("kb04"); ts, T = S.tum(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    return np.concatenate([S.deskew(sw[i][~S.dual_duplicate_mask(sw[i])], ts, T)["p"] for i in idx])


def official(repo):
    spec = importlib.util.spec_from_file_location("oxspires_eval", Path(repo) / "oxspires_tools/eval.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def main(out, repo, smoke):
    import open3d as o3d
    out = Path(out) / ("smoke" if smoke else "full"); ev = official(repo)
    ts, T = S.tum(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); sw = S.Sweeps("kb04")
    cov = np.nonzero(np.isfinite(S.interp(ts, T, sw.t)[:, 0, 0]) & np.isfinite(S.interp(ts, T, sw.t + 0.1)[:, 0, 0]))[0]
    idx = cov[len(cov) // 2: len(cov) // 2 + 30] if smoke else cov[::10]; NS = 100_000 if smoke else 1_000_000
    with RunRecord(out, dict(sweeps=len(idx), sample=NS, thresholds=TH, official_commit="b456e1e"), [S.tls_path("kb04")]) as rec:
        with Pool(16) as pool:
            M = np.concatenate(pool.map(sweeps, [c.tolist() for c in np.array_split(idx, 64) if len(c)]))
        G = xyz(read_pcd(S.tls_path("kb04")))
        Go = np.asarray(o3d.io.read_point_cloud(str(S.tls_path("kb04"))).points)
        E0 = dict(points=len(G), PASS=bool(Go.shape == G.shape and np.array_equal(Go, G))); del Go
        # official preprocessing: crop to the survey's box, 1 cm voxels
        pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(M)
        bb = o3d.geometry.AxisAlignedBoundingBox(G.min(0), G.max(0))
        X = np.asarray(pc.crop(bb).voxel_down_sample(voxel_size=0.01).points)
        d_acc, d_cmp = ev.get_distances(X, G)
        off = {str(t): ev.get_recon_metrics_from_dist(d_acc, d_cmp, precision_threshold=t, recall_threshold=t) for t in TH}
        mine = scores(distances(X, G), distances(G, X), TH)
        diffs = [abs(mine["accuracy"] - off["0.05"]["accuracy"]), abs(mine["completeness"] - off["0.05"]["completeness"])]
        for t in TH:
            diffs += [abs(mine["at"][str(t)][k] - off[str(t)][o]) for k, o in (("precision", "precision"), ("recall", "recall"), ("f_score", "f1_score"))]
        E1 = dict(max_abs_diff=float(max(diffs)), PASS=bool(max(diffs) <= 1e-12))
        res = dict(map_returns=len(M), map_points_1cm=len(X), official=off, ours=mine, E0=E0, E1=E1)
        # G1: shifts with a predicted answer
        rng = np.random.default_rng(12); s = X[rng.choice(len(X), min(NS, len(X)), replace=False)]
        tree = cKDTree(G); d0, j = tree.query(s, workers=-1); _, nb = tree.query(G[j], k=20, workers=-1)
        P = G[nb] - G[nb].mean(1, keepdims=True); n = np.linalg.eigh(np.einsum("nki,nkj->nij", P, P))[1][:, :, 0]
        sg = np.einsum("ni,ni->n", n, s - G[j]); g2 = np.maximum(d0 ** 2 - sg ** 2, 0)
        rows = []
        for d in (0.01, 0.02, 0.05, 0.1, 0.2):
            dm = tree.query(s + [d, 0, 0], workers=-1)[0]; dp = np.sqrt((sg + d * n[:, 0]) ** 2 + g2)
            rows.append(dict(shift_m=d, accuracy=float(dm.mean()), accuracy_pred=float(dp.mean()),
                             **{f"precision_{t}": float((dm < t).mean()) for t in (0.05, 0.1)}, **{f"precision_{t}_pred": float((dp < t).mean()) for t in (0.05, 0.1)}))
        base = dict(shift_m=0.0, accuracy=float(d0.mean()), **{f"precision_{t}": float((d0 < t).mean()) for t in (0.05, 0.1)})
        err = max(abs(r[f"precision_{t}"] - r[f"precision_{t}_pred"]) for r in rows if r["shift_m"] <= 0.1 for t in (0.05, 0.1))
        res["G1"] = dict(sample=len(s), unshifted=base, rows=rows, max_abs_diff=float(err), PASS=bool(err <= 0.02))
        # region and sampling
        lo, hi = X.min(0), X.max(0); inbox = np.all((G >= lo) & (G <= hi), 1)
        near = cKDTree(S.interp(ts, T, np.arange(ts[0], ts[-1], 0.5))[:, :3, 3]).query(G, distance_upper_bound=15, workers=-1)[0] < 15
        res["recall_by_region"] = {name: dict(survey_points=int(m.sum()), **{str(t): float((d_cmp[m] < t).mean()) for t in TH})
                                   for name, m in (("whole survey", np.ones(len(G), bool)), ("map's box", inbox), ("within 15 m of the path", near))}
        samp = {}
        for v in (0.01, 0.02, 0.05, 0.1):
            Y = np.asarray(pc.crop(bb).voxel_down_sample(voxel_size=v).points); da = distances(Y, G); dc = distances(G[near], Y)
            samp[str(v)] = dict(points=len(Y), accuracy=float(da.mean()), precision_0_05=float((da < 0.05).mean()), recall_0_05_near=float((dc < 0.05).mean()))
        res["sampling"] = samp
        res["PASS"] = bool(E0["PASS"] and E1["PASS"] and res["G1"]["PASS"]); rec.extra["PASS"] = res["PASS"]
        (out / "evaluate.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("official",)}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--smoke" in sys.argv)
