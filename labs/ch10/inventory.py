"""Chapter 10 lab: an inventory of the Oxford Spires files on disk, checked against the dataset paper.

    python -m labs.ch10.inventory OUT_DIR [--smoke]

For every sequence under SPIRES_ROOT/sequences: the reference trajectory (gt-tum.txt) gives duration, pose rate, gaps
and path length (positions one second apart, so that the hand's sway does not add length). The other trajectories
(vilens-slam, hba, colmap) are compared with it as the paper's Table 3 does: absolute trajectory error, RMS, after
an SE(3) Umeyama alignment, each estimated pose paired with the reference interpolated at its time. Raw files are
counted from the zip directories without reading their contents.

Values quoted from the paper (Tao et al., 2025, arXiv 2411.10546 v2): Table 3, "Len" (no unit given) and the ATE RMS
in metres; Section 3.1, LiDAR at 10 Hz, cameras at 20 Hz with identical mid-exposure timestamps.

Checks, written before running:
 L1 (units of "Len") Len is metres if every sequence's path length is within 15 % of it, seconds if every duration is.
 R1 (re-run of Table 3) every ATE of vilens-slam, hba and colmap that Table 3 gives is reproduced within
    max(0.02 m, 20 %).
 V1 (LiDAR rate) where raw/lidar-clouds.zip exists, sweeps per second of its span is 10 Hz within 1 %.
 V2 (cameras) where raw/images.zip exists, each camera runs at 20 Hz within 1 %, and at least 99 % of cam0's
    timestamps occur exactly in cam1 and cam2.
History. The smoke run failed V2: the cameras ran at 19.85, 19.79 and 19.78 Hz, and 98.9 % of cam0's stamps were in
cam2. The cause test reported under cameras.drops counts the frames missing between consecutive stamps, taking each
interval as a whole multiple of the median.
Writes inventory.json. SMOKE (--smoke): Keble College 04 only.
"""
import json, re, sys, zipfile
from pathlib import Path
import numpy as np
from recon3d.spires import ROOT, interp, tum
from recon3d.runrec import RunRecord

TABLE3 = {  # sequence: (Len, VILENS-SLAM, HBA, COLMAP); None where the table has a cross
    "2024-03-12-keble-college-02": (290, 0.06, 0.11, 0.05), "2024-03-12-keble-college-03": (280, 0.14, 0.12, 0.05),
    "2024-03-12-keble-college-04": (780, 0.16, 0.12, 0.07), "2024-03-12-keble-college-05": (710, 0.11, 0.13, 0.09),
    "2024-03-13-observatory-quarter-01": (400, 0.06, 0.05, 0.07), "2024-03-13-observatory-quarter-02": (390, 0.09, 0.08, 0.08),
    "2024-03-14-blenheim-palace-01": (490, 0.47, 0.21, 0.08), "2024-03-14-blenheim-palace-02": (390, 0.16, 0.08, 0.05),
    "2024-03-14-blenheim-palace-05": (390, 1.05, 0.14, 0.26), "2024-03-18-christ-church-01": (920, 0.06, 0.07, 0.06),
    "2024-03-18-christ-church-02": (640, 0.17, 0.12, 0.15), "2024-03-18-christ-church-03": (340, 0.03, 0.05, 0.07),
    "2024-03-20-christ-church-05": (820, 0.17, 0.12, None), "2024-05-20-bodleian-library-02": (690, 1.11, 0.89, 0.27)}
EST = ("vilens-slam", "hba", "colmap")


def umeyama(a, b, scale=False):
    """(s, R, t) minimising sum |a_i - (s R b_i + t)|^2 (Umeyama, 1991)."""
    ma, mb = a.mean(0), b.mean(0); A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(A.T @ B / len(a)); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (B ** 2).sum(1).mean()) if scale else 1.0
    return s, R, ma - s * R @ mb


def ate(ts, T, path, scale=False):
    te, Te = tum(path); G = interp(ts, T, te); ok = np.isfinite(G[:, 0, 0])
    a, b = G[ok, :3, 3], Te[ok, :3, 3]; s, R, t = umeyama(a, b, scale)
    e = a - (s * b @ R.T + t)
    return dict(rms_m=float(np.sqrt((e ** 2).sum(1).mean())), poses=int(ok.sum()), of=len(te), scale=s)


def stamps(z, prefix, ext):
    return np.sort([float(re.search(r"(\d+\.\d+)\." + ext + "$", n).group(1)) for n in z.namelist() if n.startswith(prefix) and n.endswith("." + ext)])


def sequence(d):
    tr = d / "processed/trajectory"; ts, T = tum(tr / "gt-tum.txt"); dt = np.diff(ts)
    p1 = interp(ts, T, np.arange(ts[0], ts[-1], 1.0))[:, :3, 3]; p1 = p1[np.isfinite(p1[:, 0])]
    r = dict(duration_s=float(ts[-1] - ts[0]), poses=len(ts), rate_hz=float(1 / np.median(dt)), gaps_over_0_15s=int((dt > 0.15).sum()),
             largest_gap_s=float(dt.max()), path_m=float(np.linalg.norm(np.diff(p1, axis=0), axis=1).sum()), ate={})
    for k in EST:
        if (tr / f"{k}-tum.txt").exists():
            r["ate"][k] = ate(ts, T, tr / f"{k}-tum.txt")
            if k == "colmap":
                r["ate"]["colmap_sim3"] = ate(ts, T, tr / f"{k}-tum.txt", scale=True)
    r["files"] = {str(f.relative_to(d)): f.stat().st_size for f in sorted(d.rglob("*")) if f.is_file()}
    if (d / "raw/lidar-clouds.zip").exists():
        s = stamps(zipfile.ZipFile(d / "raw/lidar-clouds.zip"), "", "pcd")
        r["lidar"] = dict(sweeps=len(s), rate_hz=float((len(s) - 1) / (s[-1] - s[0])), first_minus_gt_s=float(s[0] - ts[0]), last_minus_gt_s=float(s[-1] - ts[-1]))
    if (d / "raw/images.zip").exists():
        z = zipfile.ZipFile(d / "raw/images.zip"); c = [stamps(z, f"cam{i}/", "jpg") for i in range(3)]
        r["cameras"] = dict(images=[len(x) for x in c], rate_hz=[float((len(x) - 1) / (x[-1] - x[0])) for x in c],
                            cam0_in_cam1=float(np.isin(c[0], c[1]).mean()), cam0_in_cam2=float(np.isin(c[0], c[2]).mean()))
        # cause test for V2: are the intervals whole multiples of the median, i.e. dropped frames?
        drops = []
        for x in c:
            d = np.diff(x); m = float(np.median(d)); k = np.round(d / m)
            drops.append(dict(median_interval_s=m, max_off_multiple_s=float(np.abs(d - k * m).max()), missing_frames=int((k - 1).sum()),
                              rate_with_missing_hz=float((len(x) - 1 + (k - 1).sum()) / (x[-1] - x[0])), longest_gap_s=float(d.max())))
        r["cameras"]["drops"] = drops
        u = np.union1d(np.union1d(c[0], c[1]), c[2]); r["cameras"]["union_stamps"] = len(u)
        r["cameras"]["in_all_three"] = int(np.isin(c[0], c[1]).__and__(np.isin(c[0], c[2])).sum())
    return r


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full")
    seqs = sorted(p for p in (ROOT / "sequences").iterdir() if p.is_dir())
    if smoke:
        seqs = [p for p in seqs if p.name.endswith("keble-college-04")]
    with RunRecord(out, dict(smoke=smoke, sequences=[p.name for p in seqs]), [p / "processed/trajectory/gt-tum.txt" for p in seqs]) as rec:
        res = dict(sequences={p.name: sequence(p) for p in seqs})
        S = res["sequences"]; tab = {k: v for k, v in TABLE3.items() if k in S}
        res["L1"] = dict(path_over_len={k: S[k]["path_m"] / v[0] for k, v in tab.items()}, duration_over_len={k: S[k]["duration_s"] / v[0] for k, v in tab.items()})
        res["L1"]["unit"] = ("metres" if all(abs(x - 1) <= 0.15 for x in res["L1"]["path_over_len"].values()) else
                             "seconds" if all(abs(x - 1) <= 0.15 for x in res["L1"]["duration_over_len"].values()) else "neither")
        res["L1"]["PASS"] = res["L1"]["unit"] != "neither"
        rows = []
        for k, v in tab.items():
            for name, paper in zip(EST, v[1:]):
                if paper is not None and name in S[k]["ate"]:
                    ours = S[k]["ate"][name]["rms_m"]; rows.append(dict(sequence=k, trajectory=name, paper_m=paper, ours_m=ours, ok=bool(abs(ours - paper) <= max(0.02, 0.2 * paper))))
        res["R1"] = dict(rows=rows, reproduced=sum(r["ok"] for r in rows), of=len(rows), PASS=all(r["ok"] for r in rows))
        li = {k: v["lidar"]["rate_hz"] for k, v in S.items() if "lidar" in v}
        res["V1"] = dict(rate_hz=li, PASS=all(abs(x / 10 - 1) <= 0.01 for x in li.values()))
        ca = {k: v["cameras"] for k, v in S.items() if "cameras" in v}
        res["V2"] = dict(cameras=ca, PASS=all(all(abs(x / 20 - 1) <= 0.01 for x in c["rate_hz"]) and min(c["cam0_in_cam1"], c["cam0_in_cam2"]) >= 0.99 for c in ca.values()))
        res["PASS"] = all(res[c]["PASS"] for c in ("L1", "R1", "V1", "V2")); rec.extra["PASS"] = res["PASS"]
        (out / "inventory.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "sequences"}, indent=1))
    for k, v in res["sequences"].items():
        print(k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items() if x not in ("files", "ate")}, {e: round(a["rms_m"], 3) for e, a in v["ate"].items()})


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
