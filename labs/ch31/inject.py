"""Chapter 31.4: reconstruction error against injected pose error, for each fusion method.

    python -W error -m labs.ch31.inject RUNS_DIR [--smoke]

Data and machinery are Chapter 20's unchanged (labs/ch20/obs.py): the same region (2 x 2 squares of 25 m, chosen by
a rule that reads no survey), the same simulated static returns (condition 1: each real return moved along its ray
onto the survey's local plane, plus N(0, 2 cm) of range noise), the same fusion and the same measures. Only the pose
error changes. Every sweep is moved rigidly about its first origin by a translation t_s and a small rotation w_s:
  white  independent per sweep: t_s ~ N(0, s^2 I), w_s ~ N(0, (0.1 deg/cm * s)^2 I)
  slow   the same standard normal draws, averaged over a moving window of 100 sweeps (10 s) along the sweep index and
         rescaled to unit standard deviation per axis: the same size per sweep, but neighbouring sweeps nearly agree
for s = 0.5, 1, 2, 4 cm, with common random numbers (one set of standard normal draws, scaled). s = 0 is Chapter 20's
condition 1. Methods: TSDF (Chapter 18's projective mean), Huber TSDF (Chapter 20) and points (the returns themselves,
no fusion: precision = share of returns within 5 cm of the survey, recall = share of the survey near the path within
5 cm of a return). Level: every 4th sweep (k = 4) on the full run, every sweep on the smoke run.

Answerability, before this module was written: Chapter 20's paired precision differences have a detectable size of
about 0.02 in this region. Its condition 4 (white, s = 2 cm) lowered TSDF precision at k = 1 from 0.925 to 0.827
(-0.098) and raised the median vertex error from 3.1 to 12.6 mm. Effects of that size are answerable; at s = 0.5 cm a
quadratic fall would be about -0.006, below the detectable size, and is reported as such.

Checks, written before the first run:
 J1 (known answer, hand calculation) for white errors, the mean squared displacement of the region's returns equals
    3 s^2 + 2 (0.1 deg/cm * s)^2 E|p - c|^2 (independent small rotations about three axes; c the sweep's origin),
    within 2 % at s = 2 cm
 J2 (accounting) the applied per-sweep translations have a standard deviation within 5 % of s per axis for both
    types; the lag-1 autocorrelation along the sweep index is below 0.05 for white and above 0.95 for slow
 J3 (accounting) at every setting each method fuses the same returns as Chapter 20's condition 1 at the same level
    (their count equals the count at s = 0)
History: smoke (60 sweeps, k = 1, 520 s, no warnings): J3 PASS (1,121,370 returns at every setting); J2 FAIL; J1 FAIL
(observed / predicted 0.808). J2 cause (diag_j.py, rule written before): supported, the 60-sweep sample; over all 6,828
sweeps the draws have std 0.0199-0.0202 m (white) and 0.0200 m (slow), lag-1 < 0.01 and 0.990-0.992. J1: diag_j's
H_n refuted (20 seeds, mean 1.055); diag_j1's decomposition named the rotation term (mean 1.041, per-seed sd 0.075);
H_n2 with 200 seeds: mean 1.012 (inside 1 +- 0.02) but the smoke seed's 0.8082 lies just below the 1st percentile
(0.8083), so refuted by its rule. J1 stays failed and this line stops here until the author decides; the full run has
not been started.
Predictions (not checks): precision falls with s for every method and both types; at the same s, slow errors cost
less precision than white (neighbouring sweeps agree, so surfaces stay thin); Huber loses less than TSDF under
white errors.
"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import labs.ch15.accumulate as A
import labs.ch16.surfaces as M
import labs.ch20.obs as O
from recon3d.runrec import RunRecord
from recon3d import spires as S

SIZES = (0.005, 0.01, 0.02, 0.04); RDEG_PER_M = 0.1 / 0.01; WIN = 100; KINDS = ("mean", "huber")
G = O.G


def draws(nsw, seed=3100):
    rng = np.random.default_rng(seed); return rng.standard_normal((nsw, 3)), rng.standard_normal((nsw, 3))


def slow(z):
    k = np.ones(WIN) / WIN; y = np.stack([np.convolve(np.pad(z[:, i], (WIN // 2, WIN - 1 - WIN // 2), mode="wrap"), k, "valid") for i in range(3)], 1)
    return (y - y.mean(0)) / y.std(0)


def set_pose(kind, s, zt, zr, C):
    if kind == "slow":
        zt, zr = slow(zt), slow(zr)
    R = Rotation.from_rotvec(np.radians(RDEG_PER_M * s) * zr).as_matrix()
    G["pose"] = dict(R=R, t=s * zt, c=C); return zt, zr


def points_job(args):
    """Precision and recall at 5 cm of the condition's returns themselves (no fusion), one square."""
    (cond, k), sq = args; m = O.rows_for("static", k, 0); own = np.nonzero(m & O.in_square(sq))[0]
    P, Ov, _ = O.condition(cond, own); P = P[np.isfinite(P[:, 0])]
    d = G["tree"].query(P, distance_upper_bound=0.05, workers=1)[0]; bx = O.blocks(P, 10, G["org"])
    hp = d < 0.05; gn = G["near"][tuple(sq)]
    hr = cKDTree(P).query(G["survey"][gn], distance_upper_bound=0.05)[0] < 0.05; bg = G["near_blk"][tuple(sq)]
    return dict(square=list(sq), own=int(len(P)), triangles=0, hist={}, hist_f={},
                prec={int(b): (int(hp[bx == b].sum()), int((bx == b).sum())) for b in np.unique(bx)},
                rec={int(b): (int(hr[bg == b].sum()), int((bg == b).sum())) for b in np.unique(bg)})


def main(runs, smoke):
    tag = "smoke" if smoke else "full"; root = Path(runs) / "ch20/obs"; out = Path(runs) / "ch31/inject" / tag; out.mkdir(parents=True, exist_ok=True)
    k = 1 if smoke else 4; nb = 200 if smoke else 2000; A.init(); M.init(root / tag)
    ref18 = O.chapter18_records(runs, tag)
    cfg = dict(smoke=smoke, k=k, sizes=SIZES, rdeg_per_m=RDEG_PER_M, window=WIN, kinds=KINDS, resamples=nb)
    with RunRecord(out, cfg, [S.tls_path("kb04")]) as rec:
        sqs, *_ = O.prepare(root, root / tag, smoke, np.random.default_rng(2000), ref18)
        nsw = len(G["pose"]["c"]); C = G["pose"]["c"]; zt0, zr0 = draws(nsw)
        in_reg = np.any([O.in_square(q) for q in sqs], 0); rows = np.nonzero(O.rows_for("static", k, 0) & in_reg)[0]
        res = dict(region=[list(q) for q in sqs], level=k, returns=int(len(rows)))
        # J1, J2 on the applied errors
        used = np.unique(G["s"][rows]); j2 = {}
        for kind in ("white", "slow"):
            zt, zr = set_pose(kind, 0.02, zt0, zr0, C); t = G["pose"]["t"][used]
            ac = [float(np.corrcoef(zt[used][:-1, i], zt[used][1:, i])[0, 1]) for i in range(3)]
            j2[kind] = dict(std_m=t.std(0).tolist(), lag1=ac)
            if kind == "white":
                sub = rows[np.random.default_rng(3101).choice(len(rows), min(len(rows), 2_000_000), replace=False)]
                Q0, _, _ = O.condition("static", sub); Q1, _, _ = O.condition("pose", sub); ok = np.isfinite(Q0[:, 0]) & np.isfinite(Q1[:, 0])
                r2 = ((Q0[ok] - G["pose"]["c"][G["s"][sub][ok]]) ** 2).sum(1); sr = np.radians(RDEG_PER_M * 0.02)
                pred = 3 * 0.02 ** 2 + 2 * sr ** 2 * r2.mean(); obs = ((Q1[ok] - Q0[ok]) ** 2).sum(1).mean()
                res["J1"] = dict(observed_m2=float(obs), predicted_m2=float(pred), ratio=float(obs / pred), PASS=bool(abs(obs / pred - 1) <= 0.02))
        res["J2"] = dict(**j2, PASS=bool(all(abs(np.array(j2[x]["std_m"]) / 0.02 - 1).max() <= 0.05 for x in j2)
                                     and max(abs(np.array(j2["white"]["lag1"]))) < 0.05 and min(j2["slow"]["lag1"]) > 0.95))
        print("J1", res["J1"], "J2", res["J2"], flush=True)
        settings = [("none", 0.0)] + [(kind, s) for kind in ("white", "slow") for s in SIZES]
        runs_ = {}; t0 = time.time()
        for kind, s in settings:
            cond = "static" if kind == "none" else "pose"
            if kind != "none":
                set_pose(kind, s, zt0, zr0, C)
            jobs = [((cond, kd, k, 0), q, False) for kd in KINDS for q in sqs]
            with Pool(O.WORKERS) as pool:                                  # forked after G["pose"] is set
                rs = pool.map(O.job, jobs, chunksize=1); rp = pool.map(points_job, [((cond, k), q) for q in sqs], chunksize=1)
            for kd in KINDS:
                runs_[(kind, s, kd)] = [r for jb, r in zip(jobs, rs) if jb[0][1] == kd]
            runs_[(kind, s, "points")] = rp
            print(kind, s, {kd: sum(r["triangles"] for r in runs_[(kind, s, kd)]) for kd in KINDS}, round(time.time() - t0), "s", flush=True)
        counts = {str(key): sum(r["own"] for r in v) for key, v in runs_.items()}
        res["J3"] = dict(counts=counts, PASS=bool(len({c for key, c in counts.items() if "points" not in key}) == 1))
        sm = O.summarise(runs_, nb, np.random.default_rng(3102))
        table = {}
        for (kind, s, kd), v in sm.items():
            b = sm[("none", 0.0, kd)]
            table[f"{kind}|{s}|{kd}"] = dict(precision=v["precision"], recall=v["recall"], median_mm=v["median_mm"],
                                             d_precision=v["precision"] - b["precision"], d_precision_se=float(np.std(v["_bp"] - b["_bp"])),
                                             d_recall=v["recall"] - b["recall"], d_recall_se=float(np.std(v["_br"] - b["_br"])), triangles=v["triangles"])
        res["table"] = table; res["seconds"] = time.time() - t0
        res["PASS"] = bool(res["J1"]["PASS"] and res["J2"]["PASS"] and res["J3"]["PASS"]); rec.extra["PASS"] = res["PASS"]
        (out / "inject.json").write_text(json.dumps(res, indent=1, default=float))
        for key, v in table.items():
            print(f"{key:22s} P {v['precision']:.4f} ({v['d_precision']:+.4f} +- {v['d_precision_se']:.4f})  R {v['recall']:.4f}  median {v['median_mm']:.2f} mm", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
