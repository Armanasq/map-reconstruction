"""Chapter 1 data products from the Keble College 04 sequence (inputs for figures, renders and worked calculations).

    SPIRES_ROOT=<dataset root> python -m labs.ch01.build_data OUT_DIR [--smoke]

Products (OUT_DIR):
  traj.npz      reference trajectory (t, position, quaternion) and motion statistics
  tls.npz       survey cloud of the sequence's surroundings, 4 cm voxels (xyz float32 + offset, rgb uint8)
  accum.npz     every sweep, de-skewed with the reference trajectory, duplicates removed, fused into 5 cm voxels:
                centroid, hit count, first sweep, last sweep, distance of the centroid to the survey
  sweep.npz     one sweep: sensor-frame points, ring and intensity, world points with and without de-skewing, and
                their distances to the survey
  stats.json    numbers quoted in the chapter, each computed here

SMOKE CRITERIA (written before the first run, --smoke uses 60 sweeps):
 S1 hit counts sum exactly to the number of returns fused (bookkeeping identity).
 S2 duplicate removal drops 40-50 % of returns. Known answer: every occupied firing slot holds two echoes and 87-99 % of
    pairs are identical (data survey, 20 sweeps), so removed share = share_identical / 2, i.e. 0.43-0.50.
 S3 20 sweeps spread evenly over the covered sequence (the same 20 in smoke and full runs), duplicates removed,
    de-skewed returns at 2-10 m pooled: median distance to the survey <= 2.5 cm (survey C6 measured 2.0 cm pooled over 20
    sweeps), and the same returns without de-skewing have a larger pooled median.
    Revised 2026-12-14 by the author's ruling. The first form used one sweep and failed (2.55 cm). The cause test
    (diag_s3.py) showed single-sweep medians of 1.2-14 cm, so one sweep cannot carry a 20-sweep known answer. The
    single-sweep medians are still reported (sweep_median_by_range_m, S3_single_sweep_*), not checked.
 S4 every reference pose quaternion has unit norm within 1e-6, and the trajectory covers >= 99 % of the fused sweeps.
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz

KEY, VOX, TLS_VOX = "kb04", 0.05, 0.04


def vkey(p, v):
    i = np.floor(p / v).astype(np.int64) + (1 << 20)
    return (i[:, 0] << 42) | (i[:, 1] << 21) | i[:, 2]


def fuse(args):
    """Fuse sweeps [i0, i1) into 5 cm voxel statistics."""
    i0, i1 = args
    sw = S.Sweeps(KEY); ts, T = S.tum(S.seq_dir(KEY) / "processed/trajectory/gt-tum.txt")
    K, P, C, F, L = [], [], [], [], []; n_in = n_dup = n_keep = 0
    for i in range(i0, i1):
        a = sw[i]; dup = S.dual_duplicate_mask(a); n_in += len(a); n_dup += int(dup.sum())
        d = S.deskew(a[~dup], ts, T)
        n_keep += len(d["p"])
        if not len(d["p"]):
            continue
        k = vkey(d["p"], VOX); u, inv = np.unique(k, return_inverse=True)
        K.append(u); P.append(np.stack([np.bincount(inv, d["p"][:, j]) for j in range(3)], 1)); C.append(np.bincount(inv))
        F.append(np.full(len(u), i, np.int32)); L.append(np.full(len(u), i, np.int32))
    if not K:
        return None
    return merge(np.concatenate(K), np.concatenate(P), np.concatenate(C), np.concatenate(F), np.concatenate(L)) + (n_in, n_dup, n_keep)


def merge(k, p, c, f, l):
    u, inv = np.unique(k, return_inverse=True)
    P = np.stack([np.bincount(inv, p[:, j]) for j in range(3)], 1); C = np.bincount(inv, c).astype(np.int64)
    F = np.full(len(u), np.iinfo(np.int32).max, np.int32); np.minimum.at(F, inv, f)
    L = np.full(len(u), -1, np.int32); np.maximum.at(L, inv, l)
    return u, P, C, F, L


def load_tls(lo, hi, chunk=4_000_000):
    """The survey's points and colours in a box, and the number of all its points. Read in pieces: the whole cloud as
    float64 takes 1.6 GB, and its temporaries as much again."""
    a = read_pcd(S.tls_path(KEY)); P, C = [], []
    for s in range(0, len(a), chunk):
        b = a[s:s + chunk]; p = xyz(b); m = np.all((p >= lo) & (p <= hi), 1); P.append(p[m]); C.append(b["rgb"][m])
    p, rgb = np.concatenate(P), np.concatenate(C)
    v = rgb.view(np.uint32) if rgb.dtype.kind == "f" else rgb.astype(np.uint32)
    col = np.stack([(v >> 16) & 255, (v >> 8) & 255, v & 255], 1).astype(np.uint8)
    return p, col, int(len(a))


def main(out, smoke):
    t0 = time.time(); out = Path(out); out.mkdir(parents=True, exist_ok=True); st = {}
    ts, T = S.tum(S.seq_dir(KEY) / "processed/trajectory/gt-tum.txt")
    q = Rotation.from_matrix(T[:, :3, :3]).as_quat()                  # of unit length by construction, so S4 reads the file's own
    raw = np.loadtxt(S.seq_dir(KEY) / "processed/trajectory/gt-tum.txt", ndmin=2)[:, 4:8]
    st["S4_quat_norm_maxdev"] = float(np.abs(np.linalg.norm(raw, axis=1) - 1).max())
    # motion statistics over 0.1 s windows (one sweep), from the 20 Hz reference
    t1 = np.arange(ts[0], ts[-1] - 0.1, 0.1); A = S.interp(ts, T, t1); B = S.interp(ts, T, t1 + 0.1)
    ok = np.isfinite(A[:, 0, 0]) & np.isfinite(B[:, 0, 0]); A, B = A[ok], B[ok]
    dpos = np.linalg.norm(B[:, :3, 3] - A[:, :3, 3], axis=1)
    dang = np.degrees(np.linalg.norm(Rotation.from_matrix(np.einsum("nji,njk->nik", A[:, :3, :3], B[:, :3, :3])).as_rotvec(), axis=1))
    qs = lambda x: {f"p{int(p * 100)}": float(np.quantile(x, p)) for p in (0.5, 0.95, 0.99)}
    st["translation_per_sweep_m"] = qs(dpos); st["rotation_per_sweep_deg"] = qs(dang)
    st["path_length_m"] = float(np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1).sum()); st["duration_s"] = float(ts[-1] - ts[0])
    np.savez_compressed(out / "traj.npz", t=ts, p=T[:, :3, 3].astype(np.float32), q=q.astype(np.float32))

    sw = S.Sweeps(KEY); n = len(sw)
    cov = np.isfinite(S.interp(ts, T, sw.t)[:, 0, 0]) & np.isfinite(S.interp(ts, T, sw.t + 0.1)[:, 0, 0])
    idx = idx_all = np.nonzero(cov)[0]; st["sweeps_total"] = n; st["S4_coverage"] = float(cov.mean())
    if smoke:
        idx = idx[len(idx) // 2: len(idx) // 2 + 60]
    chunks = [(int(c[0]), int(c[-1]) + 1) for c in np.array_split(idx, max(1, min(len(idx) // 40, 400)))]
    with Pool(20) as pool:
        parts = [r for r in pool.imap_unordered(fuse, chunks) if r is not None]
    n_in = sum(r[5] for r in parts); n_dup = sum(r[6] for r in parts); n_keep = sum(r[7] for r in parts)
    u, P, C, F, L = merge(*[np.concatenate([r[j] for r in parts]) for j in range(5)])
    cen = P / C[:, None]
    st["returns_read"] = n_in; st["duplicates_removed"] = n_dup; st["S2_dup_share"] = n_dup / n_in
    st["returns_fused"] = int(C.sum()); st["voxels_5cm"] = int(len(u)); st["sweeps_fused"] = int(len(idx))

    s3 = idx_all[np.linspace(0, len(idx_all) - 1, 20).astype(int)]
    D3 = [(S.deskew(b, ts, T), S.deskew(b, ts, T, single_pose=True)) for b in (sw[j][~S.dual_duplicate_mask(sw[j])] for j in s3)]
    p3 = np.concatenate([d[0]["p"] for d in D3])
    lo, hi = cen.min(0) - 2, cen.max(0) + 2
    tp, tcol, st["tls_points_total"] = load_tls(np.minimum(lo - 40, p3.min(0) - 2), np.maximum(hi + 40, p3.max(0) + 2))
    st["tls_points_in_box"] = int(len(tp)); st["tls_bbox_m"] = (tp.max(0) - tp.min(0)).tolist()
    for v in (0.01, 0.05, 0.10):
        st[f"tls_occupied_voxels_{int(v * 100)}cm"] = int(len(np.unique(vkey(tp, v))))
    near = np.all((tp >= lo) & (tp <= hi), 1); tree = cKDTree(tp[near])
    dist, _ = tree.query(cen, distance_upper_bound=1.0, workers=-1)
    off = np.array(tp.min(0), np.float64)
    _, first = np.unique(vkey(tp, TLS_VOX), return_index=True)
    np.savez_compressed(out / "tls.npz", xyz=(tp[first] - off).astype(np.float32), rgb=tcol[first], offset=off)
    np.savez_compressed(out / "accum.npz", xyz=(cen - off).astype(np.float32), count=C.astype(np.int32), first=F, last=L,
                        dist=np.minimum(dist, 1.0).astype(np.float32), offset=off, sweep_t=sw.t)
    st["accum_dist_to_tls"] = {f"share_le_{int(c * 100)}cm": float((dist <= c).mean()) for c in (0.02, 0.05, 0.10)}

    # one sweep, with and without de-skewing
    i = int(idx[len(idx) // 2]); a = sw[i]; a = a[~S.dual_duplicate_mask(a)]
    d1 = S.deskew(a, ts, T); d0 = S.deskew(a, ts, T, single_pose=True)
    t_all = cKDTree(tp)
    e1, _ = t_all.query(d1["p"], distance_upper_bound=2.0, workers=-1); e0, _ = t_all.query(d0["p"], distance_upper_bound=2.0, workers=-1)
    pl = xyz(a)[d1["keep"]]
    np.savez_compressed(out / "sweep.npz", sensor=pl.astype(np.float32), ring=d1["ring"], intensity=a["intensity"][d1["keep"]].astype(np.float32),
                        world=(d1["p"] - off).astype(np.float32), world_noskew=(d0["p"] - off).astype(np.float32),
                        origin=(d1["o"] - off).astype(np.float32), e_deskew=np.minimum(e1, 2).astype(np.float32),
                        e_noskew=np.minimum(e0, 2).astype(np.float32), r=d1["r"].astype(np.float32), index=i, t=sw.t[i])
    m = (d1["r"] >= 2) & (d1["r"] <= 10); fin = lambda e: float(np.median(e[m & np.isfinite(e)]))
    st["sweep_index"] = i; st["S3_single_sweep_deskew_m"] = fin(e1); st["S3_single_sweep_noskew_m"] = fin(e0)
    E = [[t_all.query(d["p"][(d["r"] >= 2) & (d["r"] <= 10)], distance_upper_bound=2.0, workers=-1)[0] for d in pair] for pair in D3]
    pool = lambda k: np.concatenate([e[k] for e in E]); e3, e3n = pool(0), pool(1)
    st["S3_sweeps"] = [int(j) for j in s3]; st["S3_returns_2_10m"] = int(len(e3)); st["S3_share_beyond_2m"] = float((~np.isfinite(e3)).mean())
    st["S3_median_deskew_m"] = float(np.median(e3[np.isfinite(e3)])); st["S3_median_noskew_m"] = float(np.median(e3n[np.isfinite(e3n)]))
    st["S3_per_sweep_median_cm"] = [float(np.median(e[0][np.isfinite(e[0])]) * 100) for e in E]
    st["sweep_median_by_range_m"] = {f"{a_}-{b_}": [float(np.median(e[(d1['r'] >= a_) & (d1['r'] < b_)])) for e in (e1, e0)]
                                     for a_, b_ in ((1, 5), (5, 10), (10, 20), (20, 40), (40, 60))}
    st["checks"] = {"S1": bool(C.sum() == n_keep),
                    "S2": bool(0.40 <= st["S2_dup_share"] <= 0.50),
                    "S3": bool(st["S3_median_deskew_m"] <= 0.025 and st["S3_median_noskew_m"] > st["S3_median_deskew_m"]),
                    "S4": bool(st["S4_quat_norm_maxdev"] < 1e-6 and st["S4_coverage"] >= 0.99)}
    st["PASS"] = all(st["checks"].values()); st["smoke"] = smoke; st["elapsed_s"] = time.time() - t0
    (out / "stats.json").write_text(json.dumps(st, indent=1)); print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
