"""Smoke survey of Oxford Spires kb04 (raw LiDAR, GT poses, calibration, TLS). Read-only. Runs where the data is.

Usage:  python -m labs.survey_kb04 OUT.json [n_scans=20]
Env:    SPIRES_ROOT  dataset root (download layout: sequences/, ground_truth_map/)

PASS CRITERIA (written before the first run, known answers from independent sources in brackets)
 C1 record = 48 B, = sum(SIZE x COUNT) of the header [hand count 4+4+4+4+4+4+8+2+14], and reader byte accounting passes.
 C2 ring ids within 0..63 [Hesai QT64: 64 channels].
 C3 points per scan <= 76,800 [2 returns x 64 rings x 600 columns (0.6 deg at 10 Hz), QT64 spec] and > 30,000.
 C4 median inter-scan period 0.100 s +- 2 ms and median within-scan timestamp span 0.100 s +- 5 ms [10 Hz spin].
 C5 GT quaternions unit-norm within 1e-6, and GT covers >= 95 % of scans in time.
 C6 deskewed returns at 2-10 m: median distance to TLS (inliers < 0.3 m) <= 2.5 cm  [an earlier de-skew check on another sequence, 2.5 cm],
    and a negative control (T_base_lidar without the 180 deg yaw) median > 10 cm.
 Descriptive only: dual-return structure (share of (ring, timestamp) slots with 2 returns, share of pairs > 10 cm apart),
 range quantiles, intensity range.
"""
import json, os, re, sys, time, zipfile
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from recon3d.pcd import read_pcd, xyz

HF = Path(os.environ["SPIRES_ROOT"]).expanduser()
SEQ = HF / "sequences/2024-03-12-keble-college-04"
TLS = HF / "ground_truth_map/keble-college/merged-cloud-1cm.pcd"
# configs/sensor.yaml (oxford_spires_dataset @ b456e1e): T_base_lidar t=(0,0,0.124), q_xyzw=(0,0,1,0)
T_BL = np.eye(4); T_BL[:3, :3] = Rotation.from_quat([0, 0, 1, 0]).as_matrix(); T_BL[:3, 3] = [0, 0, 0.124]


def tum(p):
    x = np.loadtxt(p, ndmin=2); T = np.tile(np.eye(4), (len(x), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(x[:, 4:8]).as_matrix(); T[:, :3, 3] = x[:, 1:4]
    return x[:, 0], T, np.linalg.norm(x[:, 4:8], axis=1)


def interp(ts, T, tq, max_gap=0.15):
    j = np.clip(np.searchsorted(ts, tq), 1, len(ts) - 1); i = j - 1
    ok = (tq >= ts[0]) & (tq <= ts[-1]) & (ts[j] - ts[i] <= max_gap)
    w = np.clip((tq - ts[i]) / np.maximum(ts[j] - ts[i], 1e-12), 0, 1)
    R0 = Rotation.from_matrix(T[i, :3, :3]); R1 = Rotation.from_matrix(T[j, :3, :3])
    R = R0 * Rotation.from_rotvec((R0.inv() * R1).as_rotvec() * w[:, None])
    out = np.tile(np.eye(4), (len(tq), 1, 1)); out[:, :3, :3] = R.as_matrix()
    out[:, :3, 3] = (1 - w)[:, None] * T[i, :3, 3] + w[:, None] * T[j, :3, 3]; out[~ok] = np.nan
    return out


def deskew(a, TG, GG, Tbl, bin_s=0.005):
    p = xyz(a); t = a["timestamp"].astype(np.float64); r = np.linalg.norm(p, axis=1)
    m = np.isfinite(r) & (r >= 1.0) & (r <= 60.0); p, t, r = p[m], t[m], r[m]
    b = np.floor((t - t.min()) / bin_s).astype(np.int64); ub, inv = np.unique(b, return_inverse=True)
    G = interp(TG, GG, t.min() + (ub + 0.5) * bin_s) @ Tbl; T = G[inv]
    w = np.einsum("nij,nj->ni", T[:, :3, :3], p) + T[:, :3, 3]; ok = np.isfinite(w[:, 0])
    return w[ok], r[ok]


def main(out, n_scans):
    t0 = time.time(); res = {}
    z = zipfile.ZipFile(SEQ / "raw/lidar-clouds.zip")
    names = sorted(n for n in z.namelist() if n.endswith(".pcd"))
    ts = np.array([float(re.search(r"(\d+\.\d+)\.pcd$", n).group(1)) for n in names])
    res["n_scans"] = len(names); res["t0"], res["t1"] = float(ts[0]), float(ts[-1])
    dts = np.diff(ts); res["scan_period_s"] = dict(median=float(np.median(dts)), p01=float(np.quantile(dts, .01)), p99=float(np.quantile(dts, .99)), max=float(dts.max()))

    TG, GG, qn = tum(SEQ / "processed/trajectory/gt-tum.txt"); gdt = np.diff(TG)
    res["gt"] = dict(n=len(TG), t0=float(TG[0]), t1=float(TG[-1]), dt_median=float(np.median(gdt)), gaps_gt_60ms=int((gdt > 0.06).sum()),
                     gap_max=float(gdt.max()), quat_norm_maxdev=float(np.abs(qn - 1).max()))
    cov = np.isfinite(interp(TG, GG, ts)[:, 0, 0]) & np.isfinite(interp(TG, GG, ts + 0.1)[:, 0, 0]); res["gt"]["scan_coverage"] = float(cov.mean())
    for k in ("hba", "vilens-slam", "colmap"):
        tk, _, _ = tum(SEQ / f"processed/trajectory/{k}-tum.txt"); res[k] = dict(n=len(tk), dt_median=float(np.median(np.diff(tk))))

    sel = np.nonzero(cov)[0][np.linspace(0, cov.sum() - 1, n_scans).astype(int)]
    S, rec = [], None
    for i in sel:
        a = read_pcd(z.read(names[i])); rec = a.dtype.itemsize
        p = xyz(a); r = np.linalg.norm(p, axis=1); t = a["timestamp"].astype(np.float64); ring = a["ring"].astype(np.int64)
        key = ring * (1 << 40) + np.round((t - t.min()) * 1e7).astype(np.int64)  # (ring, timestamp at 0.1 us)
        u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        two = cnt[inv] == 2; o = np.argsort(key, kind="stable"); k2 = key[o]; r2 = r[o]
        pair = (k2[1:] == k2[:-1]); dr = np.abs(r2[1:] - r2[:-1])[pair]
        S.append(dict(scan=names[i], n=len(a), ring_min=int(ring.min()), ring_max=int(ring.max()), span=float(t.max() - t.min()),
                      t_name_minus_tmin=float(ts[i] - t.min()), slots=len(u), share_slots_2=float((cnt == 2).mean()), share_slots_gt2=float((cnt > 2).mean()),
                      share_pairs_gt10cm=float((dr > 0.10).mean()) if len(dr) else None, r_q=[float(x) for x in np.quantile(r[np.isfinite(r)], [.01, .5, .99])],
                      n_nonfinite=int((~np.isfinite(r)).sum()), n_zero=int((r < 0.05).sum()), intensity_max=float(a["intensity"].max())))
    res["record_bytes"] = rec; res["fields"] = list(a.dtype.names); res["scans"] = S

    # C6: deskew against TLS, crop around the sampled scan origins
    W, R, Wb = [], [], []
    Tbad = T_BL.copy(); Tbad[:3, :3] = np.eye(3)
    A = [read_pcd(z.read(names[i])) for i in sel]
    for a in A:
        w, r = deskew(a, TG, GG, T_BL); W.append(w[r < 10]); R.append(r[r < 10])
        wb, rb = deskew(a, TG, GG, Tbad); Wb.append(wb[(rb < 10) & (rb > 2)])
    W = np.concatenate(W); Wb = np.concatenate(Wb)
    tl = read_pcd(TLS); res["tls_points"] = len(tl); res["tls_fields"] = list(tl.dtype.names)
    lo, hi = W.min(0) - 1, W.max(0) + 1
    P = xyz(tl); m = np.all((P >= lo) & (P <= hi), 1); tree = cKDTree(P[m]); res["tls_crop_points"] = int(m.sum())
    d, _ = tree.query(W, distance_upper_bound=0.3, workers=-1); db, _ = tree.query(Wb, distance_upper_bound=5, workers=-1)
    res["C6"] = dict(median_m=float(np.median(d[np.isfinite(d)])), inlier_share=float(np.isfinite(d).mean()), negctl_median_m=float(np.median(np.minimum(db, 5))))

    sp = np.array([s["span"] for s in S]); n = np.array([s["n"] for s in S])
    res["checks"] = {
        "C1": bool(rec == 48), "C2": bool(all(s["ring_min"] >= 0 and s["ring_max"] <= 63 for s in S)),
        "C3": bool(n.max() <= 76800 and n.min() > 30000), "C4": bool(abs(res["scan_period_s"]["median"] - 0.1) <= 0.002 and abs(np.median(sp) - 0.1) <= 0.005),
        "C5": bool(res["gt"]["quat_norm_maxdev"] < 1e-6 and res["gt"]["scan_coverage"] >= 0.95),
        "C6": bool(res["C6"]["median_m"] <= 0.025 and res["C6"]["negctl_median_m"] > 0.10)}
    res["PASS"] = all(res["checks"].values()); res["elapsed_s"] = time.time() - t0
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "scans"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20)
