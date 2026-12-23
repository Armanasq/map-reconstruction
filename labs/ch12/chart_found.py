"""Figure 12.1: which survey points the map of Section 12.4 reaches, within and beyond 15 m of the path.

    python -m labs.ch12.chart_found OUT_DIR [--smoke]        the map and the search; writes OUT_DIR/{full,smoke}/found.npz
    python -m labs.ch12.chart_found --figure FOUND.npz STEM  STEM.webp, -dark, -narrow, -narrow-dark; prints the HTML

The map is that of labs/ch12/evaluate.py (every 10th sweep, or its 30 smoke sweeps). found.npz holds a random 600,000 survey
points (x, y, distance to the map up to 20 cm, within 15 m or not) and the path.
Check, written before running: the counts of survey points and the recall at 5 cm, whole survey and within 15 m, equal
those of results/ch12/evaluate/{full,smoke}/evaluate.json, the recall to 1e-9.
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ALT = ("Two views from above of the survey of Keble College with the path, which runs around and across two courts. Within 15 metres of the path, "
       "nearly the whole ground of both courts is found, and most missed points lie along the buildings at their edges. Beyond 15 metres, the "
       "surfaces around the courts are almost all missed.")


def main(out, smoke):
    import open3d as o3d
    from scipy.spatial import cKDTree
    from labs.ch12.evaluate import sweeps
    from recon3d import spires as S
    from recon3d.pcd import read_pcd, xyz
    tag = "smoke" if smoke else "full"; out = Path(out) / tag; out.mkdir(parents=True, exist_ok=True)
    want = json.loads((ROOT / f"results/ch12/evaluate/{tag}/evaluate.json").read_text())["recall_by_region"]
    ts, T = S.tum(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); t = S.Sweeps("kb04").t
    cov = np.nonzero(np.isfinite(S.interp(ts, T, t)[:, 0, 0]) & np.isfinite(S.interp(ts, T, t + 0.1)[:, 0, 0]))[0]
    idx = cov[len(cov) // 2: len(cov) // 2 + 30] if smoke else cov[::10]
    with Pool(4) as pool:
        M = np.concatenate(pool.map(sweeps, np.array_split(idx, min(48, len(idx)))))
    G = xyz(read_pcd(S.tls_path("kb04"))); box = o3d.geometry.AxisAlignedBoundingBox(G.min(0), G.max(0))
    X = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(M)).crop(box).voxel_down_sample(voxel_size=0.01).points); del M
    d = cKDTree(X).query(G, distance_upper_bound=0.2, workers=4)[0]
    path = S.interp(ts, T, np.arange(ts[0], ts[-1], 0.5))[:, :3, 3]
    near = cKDTree(path).query(G, distance_upper_bound=15, workers=4)[0] < 15
    for name, m in (("whole survey", np.ones(len(G), bool)), ("within 15 m of the path", near)):
        r, w = float((d[m] < 0.05).mean()), want[name]
        print(f"{name}: {m.sum():,} survey points, recall at 5 cm {r:.6f}, evaluate.json {w['0.05']:.6f}")
        if m.sum() != w["survey_points"] or abs(r - w["0.05"]) > 1e-9:
            raise SystemExit("FAIL: not the map or the survey of labs/ch12/evaluate.py")
    print(f"PASS; recall beyond 15 m: {(d[~near] < 0.05).mean():.4f} of {(~near).sum():,} points")
    s = np.random.default_rng(12).choice(len(G), 600_000, replace=False)
    np.savez_compressed(out / "found.npz", xy=G[s, :2].astype(np.float32), d=d[s].astype(np.float32), near=near[s], path=path[:, :2],
                        recall=[(d[near] < 0.05).mean(), (d[~near] < 0.05).mean()])


def figure(f):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 10})
    xy, near, hit = f["xy"], f["near"], f["d"] < 0.05; fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), sharex=True, sharey=True)
    order = np.random.default_rng(0).permutation(len(xy)); hues = np.array(["#1f6fc9", "#d1551a"])
    for ax, m, name, r in zip(axes, (near, ~near), ("Within 15 m of the path", "Beyond 15 m"), f["recall"]):
        for part in np.array_split(order[m[order]], 40):            # in turns, so that neither colour covers the other
            for h, c in zip((True, False), hues):
                q = part[hit[part] == h]; ax.scatter(*xy[q].T, s=.35, c=c, lw=0, rasterized=True)
        ax.plot(*f["path"].T, c="k", lw=1.2); ax.set_aspect("equal"); ax.set_title(f"{name}: {r:.0%} found".replace("%", " %")); ax.set_xlabel("x (m)")
    axes[0].set_xlim(-112, 108); axes[0].set_ylim(-92, 80); axes[0].set_ylabel("y (m)")
    key = [Line2D([], [], marker="o", ls="", ms=5, color=c, label=n) for c, n in zip(hues, ("found", "missed"))] + [Line2D([], [], color="k", lw=1.2, label="path")]
    axes[0].legend(handles=key, loc="upper left")
    return fig


if __name__ == "__main__":
    if sys.argv[1] == "--figure":
        sys.path.insert(0, str(ROOT / "docs/tools")); import figures
        print(figures.save(figure(np.load(sys.argv[2])), sys.argv[3], "../assets/ch12/" + Path(sys.argv[3]).name, ALT)); sys.exit()
    main(sys.argv[1], "--smoke" in sys.argv)
