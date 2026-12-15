"""Chapter 17: does free space explain carving's precision gain on the full run, or would any filter that removes as
many points do the same?

    python -m labs.ch17.diag_baseline OUT_DIR CH01_RUN CH05_RUN [--smoke]

Why. The answerability check before the lab put the reachable precision gain near +0.020 (Chapter 15's far points), and
the full run measured +0.102 while removing 47 % of the control's points. Chapter 16 found that the control's precision
falls as sweeps are added because many 5 cm voxels hold one or two returns from far, oblique beams, and carving removes
single-return voxels more often (56 %) than the others (43 %). So part of the gain may come from removing sparse voxels,
which a filter that casts no ray can do as well.

Arms, all subsets of the same control (labs.ch17.carve): points (the control), carved (the lab's filter), count (remove
as many points as carving does, those whose 5 cm voxel holds the fewest returns, ties broken at random with seed 17),
random (remove as many points at random, seed 17). Scored with Chapter 16's score() and class recall as in the lab.

Prediction, written before running: the count filter's precision gain over the control is at least 0.08, four fifths of
carving's. Decision: if carved minus count precision is above 1.96 paired se, rays add precision that return counts do
not, and the chapter says how much; otherwise the chapter says that a return-count filter matches it.
Checks, written before running:
 B1 (reproduction) the control's precision and recall equal Chapter 16's records to 1e-12
 B2 (accounting) count and random remove exactly as many points as carving
 B3 (known answer, sampling) random removal leaves precision unchanged in expectation: |random - control| below 3 se
SMOKE (--smoke): the lab's 60 smoke sweeps, 200 resamples. Writes baseline.json.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from recon3d.runrec import RunRecord
import recon3d.spires as S
import labs.ch15.accumulate as A
import labs.ch16.surfaces as M
import labs.ch17.carve as C

REF = {True: (0.8142307197134219, 0.14498961790222106), False: (0.5530766597037103, 0.9045213339157371)}


def main(out, ch01, ch05, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True); M.init(out); nb = 200 if smoke else 2000
    SW, TS, TT = A.SW, A.TS, A.TT
    cov = np.nonzero(np.isfinite(S.interp(TS, TT, SW.t)[:, 0, 0]) & np.isfinite(S.interp(TS, TT, SW.t + 0.11)[:, 0, 0]))[0]
    if smoke:
        cov = cov[len(cov) // 2: len(cov) // 2 + 60]
    with RunRecord(out, dict(smoke=smoke, sweeps=len(cov), res_m=C.RES, seed=17, resamples=nb),
                   [S.tls_path("kb04"), Path(ch01) / "tls.npz", Path(ch05) / "labels.npz"]) as rec:
        kept, R = M.build(out, cov, set(cov.tolist()), M.V5)
        P = np.concatenate([r["p"] for r in R]); n = np.concatenate([r["n"] for r in R]); del R
        tracked, Lo, *_ = C.carve(out, cov)
        k10 = A.pack(np.floor(P / M.V5).astype(np.int64) // 2); i = np.searchsorted(tracked, k10); i[i == len(tracked)] = 0
        carved = (tracked[i] == k10) & (Lo[i] > 0); nrm = int((~carved).sum()); del tracked, Lo, i, k10
        rng = np.random.default_rng(17)
        count = np.ones(len(P), bool); count[np.lexsort((rng.random(len(P)), n))[:nrm]] = False
        rand = np.ones(len(P), bool); rand[rng.permutation(len(P))[:nrm]] = False
        arms = dict(carved=carved, count=count, random=rand)
        res = dict(removed=nrm, B2=dict(count=int((~count).sum()), random=int((~rand).sum())))
        res["B2"]["PASS"] = bool(res["B2"]["count"] == nrm == res["B2"]["random"])
        res["removed_count_max_returns"] = int(n[~count].max()); res["overlap_carved_count"] = float((~carved & ~count).sum() / nrm)
        tk = np.floor(P[:, :2] / M.TILE).astype(np.int64); keys = [tuple(int(x) for x in k) for k in np.unique(tk, axis=0)]
        (out / "samples").mkdir(exist_ok=True)
        for k in keys:
            m = np.all(tk == k, 1); np.save(out / "samples" / f"{k[0]}_{k[1]}_points.npy", P[m].astype(np.float32))
            for a, keep in arms.items():
                np.save(out / "samples" / f"{k[0]}_{k[1]}_{a}.npy", P[m & keep].astype(np.float32))
        M.METHODS = ("points", "carved", "count", "random"); sc = M.score(out, keys, nb, TS, TT)
        s = {m_: dict(samples=sc["n_p"][m_], precision=sc["hits_p"][m_] / sc["n_p"][m_], recall=sc["hits_r"][m_] / sc["n_r"]) for m_ in M.METHODS}
        pairs = {}
        for a, b in (("carved", "points"), ("count", "points"), ("random", "points"), ("carved", "count")):
            ia, ib = M.METHODS.index(a), M.METHODS.index(b); d = {}
            for q, bs in (("precision", sc["bp"]), ("recall", sc["br"])):
                d[q] = s[a][q] - s[b][q]; d[q + "_se"] = float((bs[ia] - bs[ib]).std()); d[q + "_differs"] = bool(abs(d[q]) > 1.96 * d[q + "_se"])
            pairs[f"{a}-{b}"] = d
        res["scores"], res["pairs"] = s, pairs
        ref = REF[smoke]
        res["B1"] = dict(precision=s["points"]["precision"], recall=s["points"]["recall"], expected=ref,
                         PASS=bool(abs(s["points"]["precision"] - ref[0]) < 1e-12 and abs(s["points"]["recall"] - ref[1]) < 1e-12))
        r = pairs["random-points"]; res["B3"] = dict(diff=r["precision"], se=r["precision_se"], PASS=bool(abs(r["precision"]) < 3 * r["precision_se"]))
        res["prediction_count_gain_ge_0.08"] = bool(pairs["count-points"]["precision"] >= 0.08)
        res["classes"] = {a: C.class_recall(P, keep, ch01, ch05, TS, TT, nb, np.random.default_rng(1717)) for a, keep in arms.items()}
        for f in (out / "samples").glob("*.npy"):
            f.unlink()
        res["PASS"] = bool(res["B1"]["PASS"] and res["B2"]["PASS"] and res["B3"]["PASS"]); rec.extra["PASS"] = res["PASS"]
        (out / "baseline.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], a[1], a[2], "--smoke" in sys.argv)
