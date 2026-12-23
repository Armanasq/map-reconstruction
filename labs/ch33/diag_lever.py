"""Is the 0.60 m trajectory error of the full run an error of the reconstruction or of its scoring?

    python -W error -m labs.ch33.diag_lever RUNS_SFM OUT_JSON        (RUNS_SFM holds full/sparse/0 and smoke/sparse/0)

`sfm.evaluate` moves every camera pose to the base of the rig with T_CAM_BASE, whose translation (the lever arm, 69 mm)
is in metres, while the pose is in the model's unit. The similarity then multiplies the lever arm by the scale s as well.
The scored point is s * 69 mm away from the camera instead of 69 mm, in a direction that turns with the walker.

How it was found (23 Dec). A plot of the full run's error showed no pose nearer than 0.35 m to the reference. An
exploratory look at results/ch33/track.full.json showed an error of 0.56 m against the direction of travel, and
removing (s - 1) * lever arm with the reference's rotations gave an ATE of 0.035 m (full) and 0.022 m (small run). So
the predictions below on the trajectory are not blind. Those on the points and on the synthetic walk are.

Method. Fit the similarity to the camera centres, which need no lever arm, against the camera centres of the reference.
Then place the base 69 mm from each camera. Score the stored models both ways with the same frames and survey.

Checks and predictions, written before the first run
 K1 the old scoring gives the recorded ATE and point median of both runs (to 1 mm)
 K2 synthetic: the reference's own camera poses in a unit of 11.73 m are a perfect reconstruction. The new scoring gives
    an ATE below 1e-9 m, the old one between 0.5 and 0.7 m, although nothing was reconstructed
 P1 new ATE below 0.05 m for the full run and below 0.03 m for the small run
 P2 the points' median distance to the survey falls below 6 cm in the full run (old 8.8) and below 8 cm in the small (old 9.8)
 P4 each 60 s window of the full run aligned on its own (diag_ate.py) has a median ATE below 0.05 m (recorded 0.25)
 P5 the run with linear pairing falls below 0.05 m too (recorded 0.610). Its model is not stored, so its recorded track is
    corrected with the reference's rotations, which is exact up to the rotation error of the reconstruction
 P3 the rig rotations do not change, and the rig baselines change by less than 1 %

Results (23 Dec, results/ch33/diag_lever.json). K1 K2 P1 P2 P3 P4 pass, P5 failed.
 full run    ATE 0.603 -> 0.037 m, points' median 8.8 -> 3.8 cm, median window 0.25 -> 0.011 m
 small run   ATE 0.080 -> 0.021 m, points' median 9.8 -> 4.5 cm; every fourth frame 0.069 -> 0.018 m
 synthetic   0.599 m with the old scoring, 3e-14 m with the new
 linear pairing   0.610 -> 0.061 m, above the 0.05 m of P5. The path is less accurate: the same correction of the tracks of
 the two stored models is right to 2 mm, and each minute aligned on its own is off by 0.6 to 2.9 cm, so the 6.1 cm are a slow bend
"""
import json
import sys
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial import cKDTree

from labs.ch33 import sfm as S
from recon3d import spires as SP
from recon3d.pcd import read_pcd, xyz

ROOT = Path(__file__).resolve().parents[2]


class Survey:
    """Nearest survey point like one cKDTree over all points, but one part of the survey at a time, to stay under 4 GB."""

    def __init__(self, points, part=4_000_000):
        self.points, self.part = points, part

    def query(self, X, k=1, distance_upper_bound=np.inf):
        d = np.full(len(X), np.inf)
        for i in range(0, len(self.points), self.part):
            tree = cKDTree(self.points[i:i + self.part].astype(np.float64), balanced_tree=False, compact_nodes=False)   # quick to build
            d = np.minimum(d, tree.query(X, distance_upper_bound=distance_upper_bound)[0])
        return d, None


def poses(model):
    out = {}
    for im in model.images.values():
        if im.has_pose:
            cf = im.cam_from_world; cf = cf() if callable(cf) else cf
            out[int(im.name[:5]), int(im.name[7])] = np.linalg.inv(np.vstack([cf.matrix(), [0, 0, 0, 1]]))
    return out


def fit(Twc, G, new):
    """Similarity of the model (camera poses Twc, model unit) to the reference (base poses G). Returns s, R, t, ATE of the base."""
    ok = np.isfinite(G[:, 0, 0]); Twc, G = Twc[ok], G[ok]; lever = S.T_CAM_BASE[0][:3, 3]
    if not new:
        P = (Twc @ S.T_CAM_BASE[0])[:, :3, 3]; s, R, t = S.umeyama(P, G[:, :3, 3], True); B = s * P @ R.T + t
    else:
        C = Twc[:, :3, 3]; s, R, t = S.umeyama(C, (G @ np.linalg.inv(S.T_CAM_BASE[0]))[:, :3, 3], True)
        B = s * C @ R.T + t + (R @ Twc[:, :3, :3]) @ lever
    fit.base = B, ok          # for the drawing
    return s, R, t, float(np.sqrt(((B - G[:, :3, 3]) ** 2).sum(1).mean()))


def windows(t, Twc, G):
    """Median and largest ATE of the 60 s windows of diag_ate.py, each aligned on its own with the new scoring."""
    w = [fit(Twc[m], G[m], True)[3] for a in np.arange(t[0], t[-1] - 30, 60.) if (m := (t >= a) & (t < a + 60) & np.isfinite(G[:, 0, 0])).sum() >= 10]
    return dict(median_m=float(np.median(w)), largest_m=float(max(w)), windows=len(w))


def main(runs, out):
    ts, T = SP.tum(SP.seq_dir(S.KEY) / "processed/trajectory/gt-tum.txt"); res = {"lever_arm_m": float(np.linalg.norm(S.T_CAM_BASE[0][:3, 3]))}
    t = np.array(json.loads((ROOT / "results/ch33/track.full.json").read_text())["t"]); G = SP.interp(ts, T, t)
    W = G @ np.linalg.inv(S.T_CAM_BASE[0]); W[:, :3, 3] /= 11.727
    res["synthetic"] = {k: fit(W, G, k == "new")[3] for k in ("old", "new")}; print(res["synthetic"], flush=True)
    res["K2"] = bool(res["synthetic"]["new"] < 1e-9 and .5 < res["synthetic"]["old"] < .7)
    survey = Survey(xyz(read_pcd(SP.tls_path(S.KEY))))
    for n in ("full", "smoke"):
        rec = json.loads((ROOT / f"results/ch33/sfm.{n}.json").read_text()); tr = json.loads((ROOT / f"results/ch33/track.{n}.json").read_text())
        m = pycolmap.Reconstruction(Path(runs) / n / "sparse/0"); W = poses(m); G = SP.interp(ts, T, np.array(tr["t"])); Twc = np.array([W[k, 0] for k in tr["ks"]])
        X = np.array([p.xyz for p in m.points3D.values()]); r = {}
        for k in ("old", "new"):
            s, R, tt, ate = fit(Twc, G, k == "new"); B, ok = fit.base; d = survey.query(s * X @ R.T + tt, distance_upper_bound=5.)[0]
            base = {f"cam{c}": 1e3 * s * float(np.median([np.linalg.norm(W[f, c][:3, 3] - W[f, 0][:3, 3]) for f in tr["ks"] if (f, c) in W])) for c in (1, 2)}
            r["windows_new"] = windows(np.array(tr["t"]), Twc, G); r[k] = dict(ate_m=ate, scale=s, points_median_m=float(np.median(d)), within_5cm=float(np.mean(d < .05)), within_10cm=float(np.mean(d < .1)), baseline_mm=base)
        res[f"track_{n}"] = dict(t=np.array(tr["t"])[ok].tolist(), P=B.tolist())
        r["K1"] = bool(abs(r["old"]["ate_m"] - rec["trajectory"]["ate_m"]) < 1e-3 and abs(r["old"]["points_median_m"] - rec["points"]["median_m"]) < 1e-3)
        r["P3"] = bool(all(abs(r["new"]["baseline_mm"][c] / r["old"]["baseline_mm"][c] - 1) < .01 for c in ("cam1", "cam2")))
        res[n] = r; print(n, json.dumps(r, indent=1), flush=True)
    fr = S.frames(S.Images(), True)[::4]; W = poses(pycolmap.Reconstruction(Path(runs).parent / "diag_spacing/sparse/0")); ks = sorted(k for k, c in W if c == 0)
    G = SP.interp(ts, T, np.array([fr[k][0] for k in ks])); Twc = np.array([W[k, 0] for k in ks]); res["spacing"] = {k: fit(Twc, G, k == "new")[3] for k in ("old", "new")}
    d = json.loads((ROOT / "results/ch33/diag_pairing_full.json").read_text()); s = d["traj"]["scale"]; G = SP.interp(ts, T, np.array(d["track"]["t"])); P = np.array(d["track"]["P_aligned"])
    P = P - (s - 1) * (G @ np.linalg.inv(S.T_CAM_BASE[0]))[:, :3, :3] @ S.T_CAM_BASE[0][:3, 3]; ok = np.isfinite(G[:, 0, 0]); s2, R, tt = S.umeyama(P[ok], G[ok, :3, 3], True)
    res["pairing"] = dict(old=d["traj"]["ate_m"], new=float(np.sqrt(((s2 * P[ok] @ R.T + tt - G[ok, :3, 3]) ** 2).sum(1).mean())))
    res["P4"] = bool(res["full"]["windows_new"]["median_m"] < .05); res["P5"] = bool(res["pairing"]["new"] < .05); print(res["spacing"], res["pairing"], flush=True)
    res["P1"] = bool(res["full"]["new"]["ate_m"] < .05 and res["smoke"]["new"]["ate_m"] < .03)
    res["P2"] = bool(res["full"]["new"]["points_median_m"] < .06 and res["smoke"]["new"]["points_median_m"] < .08)
    print({k: v for k, v in res.items() if isinstance(v, bool)}); Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
