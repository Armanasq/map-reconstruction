"""Chapter 34: how much of the survey does the LiDAR cover, as more of its sweeps are used?

    python -W error -m labs.ch34.lidar_recall OUT_DIR --fifth K [--smoke]     K = 0 ... 4, one run each (the gs environment, no GPU)
    python -W error -m labs.ch34.lidar_recall OUT_DIR --collect

`mvs.py` compares the images with a map of every fifth sweep. That map holds a fifth of the LiDAR's data, and all of the
images were used, so which sensor covers more may depend on the thinning. Here the sweeps are divided into five sets,
0, 5, 10, ... and 1, 6, 11, ... and so on. Each set becomes a map by the rules of `mvs.py` (de-skewed with the reference
trajectory, returns at 1-60 m, first point of each 1 cm voxel, inside the survey's footprint). For every survey point of
its recall we keep the distance to the nearest map point, one file per set. The nearest point of several sets together is
the smallest of their distances. The survey is read for scoring only.

Checks, written before the first run
 R1 (the lab's record) the first set has the 712 sweeps and the 20,529,691 points in the footprint of results/ch34/mvs.full.json,
    and its recall at 5 and 10 cm within 0.001; --smoke, 50 sweeps of the first set: 1,475,742 points and the same tolerance on
    mvs.smoke.json
 R2 (accounting) the five sets hold every sweep between the first and the last image once
 R3 (another program) recall at 5 cm of one to four sets within 0.003 of an independent reader's program, which thins the survey differently:
    0.694, 0.735, 0.752, 0.762
Prediction (made knowing R3's numbers): with all five sets the recall at 5 cm lies between 0.765 and 0.775.

Results (23 Dec, results/ch34/lidar_recall.json). R1 R2 R3 pass, the prediction held. Recall at 5 cm 0.693, 0.735, 0.752, 0.762, 0.768 with one
to five sets, the images 0.743; at 10 cm 0.785 to 0.806, the images 0.814. Each set alone gives 0.693 to 0.694.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from labs.ch34.mvs import VoxelSet
from labs.ch35 import nvs
from recon3d import spires as SP
from recon3d.pcd import read_pcd

ROOT = Path(__file__).resolve().parents[2]
PART = 4_000_000


def footprint(centres):
    """The rules of labs.ch35.nerf.survey_region, reading the survey in parts: a function that tells whether points lie in the
    footprint, and every 20th survey point within 25 m of a camera."""
    G = read_pcd(SP.tls_path("kb04")); near = cKDTree(centres[:, :2]); sub, seen, low, high = [], 0, {}, {}
    for a in range(0, len(G), PART):
        P = np.stack([G[k][a:a + PART] for k in "xyz"], 1).astype(np.float64)
        N = P[near.query(P[:, :2], distance_upper_bound=25.)[0] < 25.]; sub.append(N[(-seen) % 20::20]); seen += len(N)
        c = np.floor(P[:, :2]).astype(np.int64); key = c[:, 0] * 100003 + c[:, 1]; o = np.argsort(key); ks, i = np.unique(key[o], return_index=True)
        for k, lo, hi in zip(ks.tolist(), np.minimum.reduceat(P[o, 2], i), np.maximum.reduceat(P[o, 2], i)):
            low[k] = min(lo, low.get(k, np.inf)); high[k] = max(hi, high.get(k, -np.inf))
    ks = np.array(sorted(low)); lo = np.array([low[k] for k in ks]); hi = np.array([high[k] for k in ks])

    def inside(P):
        c = np.floor(P[:, :2]).astype(np.int64); k = c[:, 0] * 100003 + c[:, 1]; j = np.clip(np.searchsorted(ks, k), 0, len(ks) - 1)
        return (ks[j] == k) & (P[:, 2] >= lo[j] - 1) & (P[:, 2] <= hi[j] + 1)
    return inside, np.concatenate(sub)


def one(out, fifth, smoke):
    fr = nvs.frames(); (s, R, t), _ = nvs.to_survey(fr); inside, sub = footprint(s * np.array([f["c2w"][:3, 3] for f in fr]) @ R.T + t)
    sw = SP.Sweeps("kb04"); ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); tt = [f["t"] for f in fr]
    every = np.nonzero((sw.t >= min(tt)) & (sw.t <= max(tt)))[0]; idx = every[fifth::5][:50 if smoke else None]
    print("survey points", len(sub), "sweeps", len(idx), "of", len(every), flush=True); vs = VoxelSet()
    for a in range(0, len(idx), 50):
        P = [SP.deskew(sw[j], ts, T)["p"] for j in idx[a:a + 50]]; vs.add(np.concatenate([p[np.isfinite(p).all(1)] for p in P]))
    P = vs.pts; vs.keys = None; P = P[inside(P)].astype(np.float32); vs.pts = None; print("points in the footprint", len(P), flush=True)
    d = cKDTree(P, balanced_tree=False, compact_nodes=False).query(sub, distance_upper_bound=1.)[0].astype(np.float32)
    np.savez(out / f"fifth{fifth}.npz", d=d, idx=idx, every=len(every), points=len(P))
    r = dict(sweeps=len(idx), in_region=len(P), recall_5cm=float(np.mean(d < .05)), recall_10cm=float(np.mean(d < .1))); print(r)
    if fifth == 0:
        rec = json.loads((ROOT / f"results/ch34/mvs.{'smoke' if smoke else 'full'}.json").read_text())["lidar_map"]
        ok = r["sweeps"] == rec["sweeps"] and r["in_region"] == rec["in_region"] and all(abs(r[k] - rec[k]) < 1e-3 for k in ("recall_5cm", "recall_10cm"))
        print("R1", "PASS" if ok else "FAIL", {k: rec[k] for k in r})


def collect(out):
    Z = [dict(np.load(out / f"fifth{k}.npz")) for k in range(5)]; d = np.full(len(Z[0]["d"]), np.inf); rows, n = [], 0
    rec = json.loads((ROOT / "results/ch34/mvs.full.json").read_text()); L, M = rec["lidar_map"], rec["mvs"]
    for z in Z:
        d = np.minimum(d, z["d"]); n += len(z["idx"]); rows.append(dict(sweeps=n, recall_5cm=float(np.mean(d < .05)), recall_10cm=float(np.mean(d < .1)), alone_5cm=float(np.mean(z["d"] < .05)))); print(rows[-1])
    q = rows[0]; other = (.694, .735, .752, .762)
    res = dict(survey_points=len(d), rows=rows, images=dict(recall_5cm=M["recall_5cm"], recall_10cm=M["recall_10cm"]),
               R1=bool(q["sweeps"] == L["sweeps"] and int(Z[0]["points"]) == L["in_region"] and all(abs(q[k] - L[k]) < 1e-3 for k in ("recall_5cm", "recall_10cm"))),
               R2=bool(len(np.unique(np.concatenate([z["idx"] for z in Z]))) == n == int(Z[0]["every"])),
               R3=bool(all(abs(r["recall_5cm"] - o) < .003 for r, o in zip(rows, other))), prediction=bool(.765 < rows[-1]["recall_5cm"] < .775))
    print({k: v for k, v in res.items() if isinstance(v, bool)}); (out / "lidar_recall.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("out", type=Path); a.add_argument("--fifth", type=int); a.add_argument("--smoke", action="store_true"); a.add_argument("--collect", action="store_true"); a = a.parse_args()
    out = a.out / "smoke" if a.smoke else a.out; out.mkdir(parents=True, exist_ok=True)
    collect(out) if a.collect else one(out, a.fifth, a.smoke)
