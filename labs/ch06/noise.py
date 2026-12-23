"""Chapter 6 lab, part 2: range noise, intensity and echo pairs of the QT64, measured on surveyed planar patches.

    python -m labs.ch06.noise CH01_RUN LABELS OUT_DIR [--smoke]

CH01_RUN holds tls.npz (the survey, 4 cm voxels); LABELS is labels.npz of Chapter 5. Every STEP-th raw sweep of Keble
College 04 is de-skewed with the reference trajectory (recon3d.spires.deskew). Each return is matched to its nearest
survey point; it is used for noise if that point is labelled planar and lies within 15 cm. The survey normal there
(PCA of 32 neighbours) gives the signed residual d = (p - q) . n and the incidence angle between beam and normal.

Pose error moves all returns of one patch together, so residuals are centred per patch: the median d of each (sweep,
0.5 m survey cell) with at least 10 returns is subtracted. The spread left is the sensor's, plus the survey's own
roughness at the 4 mm level. Range noise along the beam is sigma_n / cos(incidence), with sigma_n = 1.4826 x MAD of the
centred residuals in a bin. Patch centring with m returns shrinks the spread, and it is not corrected. This docstring first gave
the factor as sqrt((m - 1) / m), at most 5 % for m >= 10. That is the factor of mean centring. For the median centring and
the MAD used here it is lower: unit Gaussian noise reads 0.87 at m = 10, 0.92 at 15, 0.94 at 20, 0.96 at 30 and 0.98 at 50
(4 million draws each), because the median of a small patch is one of its own residuals or lies between two. The column
`shrink` measures it per bin (H_shrink below).

Checks, written before running:
 N1 (manual) the range noise at 2 to 10 m and incidence below 30 deg is between 1 and 3 cm; the QT64 manual states a
    range precision of 2 cm (typical, 1 sigma).
 N2 (arithmetic) adding Gaussian noise of 3 cm along each beam to the same returns raises the N1 value to within 10 %
    of sqrt(sigma^2 + 3^2), where sigma is the N1 value without it. This checks the estimator, not the sensor.
Reported: range noise and median intensity by range and incidence; the median uncentred residual by range (sensor
bias plus whatever pose error remains, not separable here); the survey labels under the near and far echo of pairs that
differ by more than 10 cm, against all returns; percentiles of the separation of differing pairs.
SMOKE (--smoke): 5 sweeps.

H_shrink (added 22 Dec, rule written before the run). Median centring plus the MAD reads low on small patches, and far
patches hold fewer returns. Is the fall of the noise with range (1.20 cm at 4 to 6 m, 0.87 cm at 10 to 15 m, incidence
below 15 deg, a ratio of 0.73) made by the estimator? Unit Gaussian noise is sent through the same patches and the same
centring; its robust spread in a bin is the factor by which that bin reads low (`shrink`), if the real noise is Gaussian
and independent between returns. With every bin divided by its factor: supported if the ratio of the two bins is 0.90 or
more, refuted if it stays below 0.85, undecided between. Known answers: all values published before this column was added
are unchanged (the unit noise has its own generator), and every factor lies between 0.80 and 1.00.
Result: refuted, ratio 0.76. The noise does fall with range. All published values were unchanged. The range check on the
factors failed: two are 1.007 and 1.006. Tested cause: with 10,000 returns in patches of 373 a factor scatters by 0.009
around 0.997, so an upper bound of exactly 1 left no room for sampling. The check stays failed.

Corrected on 23 Dec: `shrink` and the verdict above are wrong. This program keeps both records of an echo that was written
twice (96 % of the firings), so a patch of 14 records holds about 7 measurements, and unit noise drawn for each record
corrects too little. labs/ch06/noise_copies.py counts every firing once: by pairs of returns the noise at 10 to 15 m is
0.92 of that at 4 to 6 m. The program and its record are kept as they were run.

History. The first full run used the PCA normal with its arbitrary sign, so neighbouring returns of one patch could
have residuals of opposite sign, the per-patch centring was wrong and the median residual by range meant nothing. That
run gave N1 = 1.61 cm and N2 = 3.45 cm (predicted 3.41), both passing. Normals now point towards the sensor and d > 0
means the return is short of the survey surface.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import geom, spires
from recon3d.pcd import xyz
from recon3d.runrec import RunRecord

R_EDGES = [1, 2, 4, 6, 10, 15, 25, 60]
I_EDGES = [0, 15, 30, 45, 60, 75, 90]


def robust_sd(x):
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else None


def main(ch01, labels, out, smoke):
    ch01, out = Path(ch01), Path(out) / ("smoke" if smoke else "full")
    S = spires.Sweeps("kb04"); ts, T = spires.tum(spires.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    idx = np.linspace(0, len(S) - 1, 5).astype(int) if smoke else np.arange(0, len(S), 20)
    with RunRecord(out, dict(sweeps=idx.tolist(), gate_m=0.15, cell_m=0.5, min_patch=10, added_sd_m=0.03), [ch01 / "tls.npz", Path(labels)]) as rec:
        t = np.load(ch01 / "tls.npz"); off = t["offset"].astype(np.float64); x = t["xyz"].astype(np.float64); lab = np.load(labels)["label"]
        tree = cKDTree(x); rng = np.random.default_rng(0); unit = np.random.default_rng(7)
        cols = {k: [] for k in ("d", "dn", "z", "inc", "r", "it", "cell", "sweep")}
        lab_all = np.zeros(5, np.int64); lab_near = np.zeros(5, np.int64); lab_far = np.zeros(5, np.int64); sep = []
        normal = np.zeros((len(x), 3)); pl = np.nonzero(lab == 1)[0]; normal[pl] = geom.local_pca(x[pl], tree)[1]
        for k, i in enumerate(idx):
            a = S[i]; D = spires.deskew(a, ts, T)
            if len(D["p"]) == 0:
                continue
            p = D["p"] - off; o = D["o"] - off
            dq, j = tree.query(p, workers=-1); lq = lab[j]; lab_all += np.bincount(lq, minlength=5)
            # echo pairs in the sensor frame, as in labs.ch06.firing; label of the survey point under each echo
            ps = xyz(a)[D["keep"]]; az = np.degrees(np.arctan2(ps[:, 1], ps[:, 0])) % 360; r = D["r"]
            o_ = np.lexsort((az, D["ring"])); rs, azs = D["ring"][o_], az[o_]
            sid = np.cumsum(np.r_[True, (rs[1:] != rs[:-1]) | (np.diff(azs) > 0.05)]) - 1
            cnt = np.bincount(sid); two = np.nonzero(cnt == 2)[0]; st = np.searchsorted(sid, two)
            e1, e2 = o_[st], o_[st + 1]; dr = np.abs(r[e1] - r[e2]); d10 = dr > 0.10
            near = np.where(r[e1] < r[e2], e1, e2)[d10]; far = np.where(r[e1] < r[e2], e2, e1)[d10]
            lab_near += np.bincount(lq[near], minlength=5); lab_far += np.bincount(lq[far], minlength=5); sep.append(dr[dr > 1e-4])
            # noise on planar survey points
            m = (lq == 1) & (dq < 0.15)
            jj = j[m]; n = normal[jj]
            beam = p[m] - o[m]; rr = np.linalg.norm(beam, axis=1); u = beam / rr[:, None]
            n = n * -np.sign((u * n).sum(1))[:, None]                                   # towards the sensor: d > 0 is short
            dd = ((p[m] - x[jj]) * n).sum(1); cosi = np.abs((u * n).sum(1))
            noise = rng.normal(0, 0.03, len(rr)); dn = dd + noise * (u * n).sum(1)          # 3 cm along the beam, projected
            cell = np.floor(x[jj] / 0.5).astype(np.int64); cell = (cell[:, 0] * 100003 + cell[:, 1]) * 100019 + cell[:, 2]
            for key, v in (("d", dd), ("dn", dn), ("z", unit.normal(0, 1, len(rr))), ("inc", np.degrees(np.arccos(np.clip(cosi, 0, 1)))), ("r", rr),
                           ("it", a["intensity"][D["keep"]][m].astype(np.float64)), ("cell", cell), ("sweep", np.full(len(rr), k))):
                cols[key].append(v)
        c = {k: np.concatenate(v) for k, v in cols.items()}
        # centre per (sweep, cell)
        key = c["cell"] * 1000 + c["sweep"]; u_, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        ok = cnt[inv] >= 10
        def centred(v):
            o_ = np.argsort(inv, kind="stable"); med = np.zeros(len(u_))
            starts = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(u_)))[:-1]]
            sv = v[o_]
            for g in np.nonzero(cnt >= 10)[0]:
                med[g] = np.median(sv[starts[g]:starts[g] + cnt[g]])
            return v - med[inv]
        cd, cdn, cz = centred(c["d"]), centred(c["dn"]), centred(c["z"])
        cosi = np.cos(np.radians(c["inc"]))
        tab = []
        for r0, r1 in zip(R_EDGES[:-1], R_EDGES[1:]):
            for i0, i1 in zip(I_EDGES[:-1], I_EDGES[1:]):
                b = ok & (c["r"] >= r0) & (c["r"] < r1) & (c["inc"] >= i0) & (c["inc"] < i1)
                if b.sum() >= 200:
                    tab.append(dict(r=[r0, r1], inc=[i0, i1], n=int(b.sum()), sd_normal_cm=robust_sd(cd[b]) * 100,
                                    sd_range_cm=robust_sd(cd[b] / cosi[b]) * 100, shrink=robust_sd(cz[b]),
                                    median_patch=int(np.median(cnt[inv][b])), intensity_p50=float(np.median(c["it"][b]))))
        ref = ok & (c["r"] >= 2) & (c["r"] < 10) & (c["inc"] < 30)
        s0 = robust_sd(cd[ref] / cosi[ref]) * 100; s1 = robust_sd(cdn[ref] / cosi[ref]) * 100
        N1 = dict(n=int(ref.sum()), sd_range_cm=s0, shrink=robust_sd(cz[ref]), PASS=bool(1 <= s0 <= 3))
        N2 = dict(sd_with_3cm_added_cm=s1, predicted_cm=float(np.hypot(s0, 3)), PASS=bool(abs(s1 / np.hypot(s0, 3) - 1) <= 0.10))
        bias = [dict(r=[r0, r1], median_d_cm=float(np.median(c["d"][(c["r"] >= r0) & (c["r"] < r1)]) * 100)) for r0, r1 in zip(R_EDGES[:-1], R_EDGES[1:])
                if ((c["r"] >= r0) & (c["r"] < r1)).sum() >= 200]
        sp = np.concatenate(sep)
        far, near = (next((q["sd_range_cm"] / q["shrink"] for q in tab if q["r"] == w and q["inc"] == [0, 15]), None) for w in ([10, 15], [4, 6]))
        ratio = far / near if far and near else None
        H = dict(ratio_corrected=ratio, verdict=None if ratio is None else "supported" if ratio >= 0.90 else "refuted" if ratio < 0.85 else "undecided",
                 factors_in_range=bool(all(0.80 <= q["shrink"] <= 1.0 for q in tab)))
        res = dict(H_shrink=H, sweeps=len(idx), returns_used=int(ok.sum()), patches=int((cnt >= 10).sum()), table=tab, bias=bias,
                   pairs=dict(labels_all=lab_all.tolist(), labels_near=lab_near.tolist(), labels_far=lab_far.tolist(),
                              sep_m=dict(min=float(sp.min()), p1=float(np.percentile(sp, 1)), p5=float(np.percentile(sp, 5)), p50=float(np.median(sp)))),
                   N1=N1, N2=N2)
        res["PASS"] = bool(N1["PASS"] and N2["PASS"]); rec.extra["PASS"] = res["PASS"]
        (out / "noise.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "table"}, indent=1))
    for row in tab:
        print(row)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], "--smoke" in sys.argv)
