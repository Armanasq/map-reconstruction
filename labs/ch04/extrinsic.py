"""Chapter 4: what wrong frame conventions do to a real map of Keble College 04.

    SPIRES_ROOT=<dataset root> python -m labs.ch04.extrinsic CH01_RUN OUT_DIR [--smoke]

CH01_RUN is Chapter 1's run directory (stats.json names the 20 sweeps of its check S3). Each sweep is de-skewed with the
reference trajectory exactly as in Chapter 1, once per variant, and every return at 2-10 m is compared with the survey
(nearest survey point, searched up to 2 m).

The rig's LiDAR extrinsic is T_base_lidar = (t = [0, 0, 0.124] m, q_xyzw = [0, 0, 1, 0]), a half turn about z. Variants:
  V0 correct
  V1 rotation of the extrinsic left out (identity): a half-turn error about the sensor's z axis
  V2 the extrinsic quaternion read scalar-first, (w, x, y, z) = (0, 0, 1, 0): a half turn about y instead of z
  V3 the extrinsic inverted (T_lidar_base used as T_base_lidar): for this rig only the translation changes sign
  V4 the trajectory's quaternions read scalar-first
  V5 the trajectory's quaternions taken in the JPL convention, which for the same four numbers is the inverse rotation
  yaw sweep: V0 followed by a yaw error theta about the sensor's z axis, theta from 0.1 to 180 degrees

Answerability: the 2-10 m returns of V0 sit a median 2.1 cm from the survey (Chapter 1, S3). A yaw error theta moves a
return at horizontal range rho by 2 rho sin(theta / 2), so at rho = 5 m errors below about 0.25 degrees move returns less
than that floor. The sweep reports where the median starts to rise; small angles are expected to be invisible in it.

Checks, written before running:
 K0 (consistency with Chapter 1, not an independent answer) V0 reproduces Chapter 1: the pooled median of the finite
    distances equals S3_median_deskew_m within 1e-9 m and the number of returns equals S3_returns_2_10m. Smoke: the
    median of each of the two sweeps equals S3_per_sweep_median_cm within 1e-7 cm.
 K1 (closed form, per return) with p = (x, y, z) a return in the sensor frame, the world points of V1, V2 and V3 lie
    from those of V0 at exactly 2 sqrt(x^2 + y^2), 2 sqrt(y^2 + z^2) and 0.248 m. Every return within 1e-6 m.
 K2 the yaw sweep at 180 degrees reproduces V1 within 1e-9 m (two half turns about z cancel).
Measured, no criterion: for each variant the median distance, the shares within 5 and 10 cm, the share with no survey
point within 2 m; the median displacement from V0. Writes extrinsic.json and maps.npz (top-down data for the figure).
SMOKE (--smoke): the first two of the 20 sweeps.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S, se3
from recon3d.pcd import xyz
from recon3d.runrec import RunRecord
from labs.ch01.build_data import load_tls

KEY = "kb04"; YAW = [0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 45, 90, 180]


def variants(T_bl, T):
    Rz = lambda deg: se3.make(se3.exp_so3(np.radians(deg) * np.array([0, 0, 1.0])), np.zeros(3))
    t = T_bl[:3, 3]
    v = {"V0": (T_bl, T), "V1": (se3.make(np.eye(3), t), T), "V2": (se3.make(se3.quat_to_rot([0, 0, 1, 0], "wxyz"), t), T),
         "V3": (se3.inv(T_bl), T)}
    q = np.array([se3.rot_to_quat(R) for R in T[:, :3, :3]])                       # x, y, z, w as stored in the file
    T4 = T.copy(); T4[:, :3, :3] = [se3.quat_to_rot(x, "wxyz") for x in q]; v["V4"] = (T_bl, T4)
    T5 = T.copy(); T5[:, :3, :3] = np.transpose(T[:, :3, :3], (0, 2, 1)); v["V5"] = (T_bl, T5)
    for d in YAW:
        v[f"yaw_{d:g}"] = (T_bl @ Rz(d), T)
    return v


def main(ch01, out, smoke):
    ch01 = Path(ch01); out = Path(out) / ("smoke" if smoke else "full")
    st = json.loads((ch01 / "stats.json").read_text()); idx = st["S3_sweeps"][:2] if smoke else st["S3_sweeps"]
    gt = S.seq_dir(KEY) / "processed/trajectory/gt-tum.txt"
    cfg = dict(sweeps=idx, range_m=[2, 10], search_m=2.0, yaw_deg=YAW, smoke=smoke)
    with RunRecord(out, cfg, [ch01 / "stats.json", gt, S.tls_path(KEY), S.seq_dir(KEY) / "raw/lidar-clouds.zip"]) as rec:
        ts, T = S.tum(gt); sw = S.Sweeps(KEY); V = variants(S.T_BASE_LIDAR, T)
        sweeps = [sw[j][~S.dual_duplicate_mask(sw[j])] for j in idx]
        P = {k: [S.deskew(a, ts, Tt, T_bl=Tb) for a in sweeps] for k, (Tb, Tt) in V.items()}
        allp = np.concatenate([d["p"] for k in ("V0", "V1", "V2", "V3") for d in P[k]])
        tp, _, _ = load_tls(allp.min(0) - 2, allp.max(0) + 2); tree = cKDTree(tp)
        sensor = [xyz(a)[d["keep"]] for a, d in zip(sweeps, P["V0"])]
        res = dict(n_survey_points=int(len(tp)), variants={})
        band = [(d["r"] >= 2) & (d["r"] <= 10) for d in P["V0"]]
        rho = np.concatenate([np.linalg.norm(s[:, :2], axis=1)[b] for s, b in zip(sensor, band)])
        res["median_horizontal_range_2_10_m"] = float(np.median(rho))
        e = {}
        for k, ds in P.items():
            assert all(len(d["p"]) == len(d0["p"]) and (d["keep"] == d0["keep"]).all() for d, d0 in zip(ds, P["V0"])), k
            e[k] = [tree.query(d["p"][b], distance_upper_bound=2.0, workers=-1)[0] for d, b in zip(ds, band)]
            x = np.concatenate(e[k]); f = np.isfinite(x)
            disp = np.concatenate([np.linalg.norm(d["p"][b] - d0["p"][b], axis=1) for d, d0, b in zip(ds, P["V0"], band)])
            res["variants"][k] = dict(n=int(len(x)), median_finite_m=float(np.median(x[f])) if f.any() else None,
                                      median_all_m=float(np.median(x)) if np.isfinite(np.median(x)) else None,
                                      share_le_5cm=float((x <= 0.05).mean()), share_le_10cm=float((x <= 0.10).mean()),
                                      share_beyond_2m=float((~f).mean()), median_displacement_m=float(np.median(disp)),
                                      per_sweep_median_finite_cm=[float(np.median(z[np.isfinite(z)]) * 100) for z in e[k]])
        v0 = res["variants"]["V0"]
        if smoke:
            K0 = dict(per_sweep_cm=v0["per_sweep_median_finite_cm"], ch01=st["S3_per_sweep_median_cm"][:2])
            K0["PASS"] = bool(np.allclose(K0["per_sweep_cm"], K0["ch01"], rtol=0, atol=1e-7))
        else:
            K0 = dict(median_m=v0["median_finite_m"], ch01=st["S3_median_deskew_m"], n=v0["n"], ch01_n=st["S3_returns_2_10m"])
            K0["PASS"] = bool(abs(K0["median_m"] - K0["ch01"]) < 1e-9 and K0["n"] == K0["ch01_n"])
        dev = {}
        for k, f in (("V1", lambda s: 2 * np.hypot(s[:, 0], s[:, 1])), ("V2", lambda s: 2 * np.hypot(s[:, 1], s[:, 2])), ("V3", lambda s: np.full(len(s), 0.248))):
            dev[k] = float(max(np.abs(np.linalg.norm(d["p"] - d0["p"], axis=1) - f(s)).max() for d, d0, s in zip(P[k], P["V0"], sensor)))
        K1 = dict(max_dev_m=dev, PASS=bool(max(dev.values()) < 1e-6))
        k2 = float(max(np.abs(d["p"] - d1["p"]).max() for d, d1 in zip(P["yaw_180"], P["V1"])))
        K2 = dict(max_dev_m=k2, PASS=bool(k2 < 1e-9))
        res.update(K0=K0, K1=K1, K2=K2, PASS=bool(K0["PASS"] and K1["PASS"] and K2["PASS"])); rec.extra["PASS"] = res["PASS"]
        out.mkdir(parents=True, exist_ok=True); (out / "extrinsic.json").write_text(json.dumps(res, indent=1))
        rng = np.random.default_rng(0); maps = {}
        for k in ("V0", "V1", "V2", "V3", "V4", "V5"):
            p = np.concatenate([d["p"] for d in P[k]]); dd = tree.query(p, distance_upper_bound=2.0, workers=-1)[0]
            s = rng.choice(len(p), min(len(p), 400_000), replace=False)
            maps[k] = np.c_[p[s], np.minimum(dd[s], 9.0)].astype(np.float32)
        ts_ = rng.choice(len(tp), min(len(tp), 600_000), replace=False)
        np.savez_compressed(out / "maps.npz", survey=tp[ts_].astype(np.float32), **maps)
    print(json.dumps({k: v for k, v in res.items() if k != "variants"}))
    for k, v in res["variants"].items():
        print(k, {a: v[a] for a in ("median_finite_m", "median_all_m", "share_le_10cm", "share_beyond_2m", "median_displacement_m")})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--smoke" in sys.argv)
