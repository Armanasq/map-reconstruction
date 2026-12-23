"""Chapter 31.4: the study of injected errors repeated over many draws of the errors.

    python -W error -m labs.ch31.repeat RUNS_DIR OUT_JSON [--draws N] [--sizes 0.02,0.01,0.04] [--seconds S]

inject.py draws the errors once. Its 60 sweeps span 6 s of a slow error averaged over 10 s, which is close to a single random offset, and its bootstrap over
10 m blocks holds that one offset fixed. The slow errors were also scaled over all 6,828 sweeps, so within the 60 sweeps their size was not the
stated one. Here the same data, fusion and scores are used with new draws, and each draw of either kind is scaled so that the root mean square of its
translations over the 60 sweeps and three axes is exactly s, and that of its rotations exactly 0.1 deg per cm of s. The same draws serve every size.
The simulated returns before the pose error are the same in all settings and are computed once.

Written before the first run:
 K0 (known answer) seed 3100 without the new scaling gives inject.json's precision at 2 cm for TSDF and points, white and slow, exactly
 K1 (accounting) the realised sizes equal the nominal ones to 1e-9 relative
 Question 1, at each size, for the TSDF and for the points: slow differs from white if the mean paired difference over the draws exceeds both the 97.5 %
    point of Student's t times its standard error and 0.02, the smallest difference this region can show
 Question 2, slow errors: the TSDF differs from the points, by the same rule. If it does, a candidate cause is that points are dense near the sensor
    while the mesh is sampled evenly over its area. The points are scored a second time, each weighted by 1 / (number of undisplaced returns in its 10 cm
    voxel). The candidate is supported if the TSDF no longer differs from the weighted points by the rule
 Answerability: an earlier check's four draws at 2 cm scattered by 0.08 for slow TSDF, with a mean difference from white of 0.05. With n draws the difference
    detectable in four of five studies is about 2.8 * 0.08 / sqrt(n): 0.07 with 10 draws, 0.05 with 20. 20 draws at each size
Changed during the run, for its time only (a loaded machine, 100 s per setting instead of 35) and with two draws at 4 cm seen: 10 draws at 4 cm. Sizes 1 and 2 cm keep 20.
Smoke run, one draw at 2 cm: K0 and K1 pass, 35 s per setting.
History is kept in results/ch31/CHECKS.md. The output is written after every setting and a second call goes on where the first stopped.
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import t as student

import labs.ch15.accumulate as A
import labs.ch16.surfaces as M
from labs.ch31 import inject as I

O, G = I.O, I.O.G; FIRST = 3200; HOW = ("tsdf", "points", "weighted")


def scaled(z, used):
    """z (sweeps, 3) divided by its root mean square over the used sweeps."""
    return z / np.sqrt((z[used] ** 2).mean())


def errors(kind, s, seed, used, C, rescale=True):
    """Sets the pose error of one draw and returns its realised sizes over the used sweeps (m, deg)."""
    zt, zr = I.draws(len(C), seed)
    if kind == "slow":
        zt, zr = I.slow(zt), I.slow(zr)
    if rescale:
        zt, zr = scaled(zt, used), scaled(zr, used)
    R = I.Rotation.from_rotvec(np.radians(I.RDEG_PER_M * s) * zr); G["pose"] = dict(R=R.as_matrix(), t=s * zt, c=C)
    return float(np.sqrt((G["pose"]["t"][used] ** 2).mean())), float(np.degrees(np.sqrt((R.as_rotvec()[used] ** 2).mean())))


def cached():
    """Chapter 20's snapping, computed once for all rows of the region and its halo."""
    whole, snap = O.condition, O.snapped; n = len(G["P"]); G["snap"] = snap(G["P"].astype(np.float64), G["O"][G["g"]])
    def condition(cond, idx):
        G["rows"] = idx; return whole(cond, idx)
    O.condition = condition; O.snapped = lambda P, Ov: G["snap"][G["rows"]]; return n


def one(args):
    """(kind, s, seed, rescale), square -> hits and totals of the TSDF, the points and the weighted points."""
    (kind, s, seed, rescale), sq = args; real = errors(kind, s, seed, G["used"], G["centre"], rescale)
    a = np.sum(list(O.job((("pose", "mean", 1, 0), sq, False))["prec"].values()), 0)
    own = np.nonzero(O.rows_for("static", 1, 0) & O.in_square(sq))[0]; P, _, _ = O.condition("pose", own); ok = np.isfinite(P[:, 0])
    hit = G["tree"].query(P[ok], distance_upper_bound=0.05)[0] < 0.05
    _, inv, cnt = np.unique(np.floor(G["snap"][own][ok] / 0.1).astype(np.int64), axis=0, return_inverse=True, return_counts=True); w = 1 / cnt[inv.ravel()]
    return a.tolist(), [int(hit.sum()), int(len(hit))], [float(w[hit].sum()), float(w.sum())], real


def compare(x, y):
    d = np.array(x) - np.array(y); n = len(d); se = d.std(ddof=1) / np.sqrt(n)
    return dict(draws=n, mean=float(d.mean()), se=float(se), sd=float(d.std(ddof=1)), differs=bool(abs(d.mean()) > student.ppf(0.975, n - 1) * se and abs(d.mean()) > 0.02))


def summary(runs, sizes):
    out = {}
    for s in sizes:
        v = {k: {r["seed"]: r for r in runs if r["kind"] == k and r["s"] == s and r["rescaled"]} for k in ("white", "slow")}; both = sorted(set(v["white"]) & set(v["slow"]))
        if len(both) < 2:
            continue
        p = {(k, h): [v[k][q][h] for q in both] for k in v for h in HOW}
        out[str(s)] = dict(draws=len(both), precision={f"{k}|{h}": dict(mean=float(np.mean(x)), sd=float(np.std(x, ddof=1)), low=float(min(x)), high=float(max(x))) for (k, h), x in p.items()},
                           slow_minus_white={h: compare(p["slow", h], p["white", h]) for h in HOW},
                           tsdf_minus_points={k: compare(p[k, "tsdf"], p[k, "points"]) for k in v}, tsdf_minus_weighted={k: compare(p[k, "tsdf"], p[k, "weighted"]) for k in v})
    return out


def main(runs, out, ndraws, sizes, seconds):
    begin = time.time(); root = Path(runs) / "ch20/obs"; A.init(); M.init(root / "smoke"); out = Path(out)
    res = json.loads(out.read_text()) if out.exists() else dict(runs=[])
    sqs, *_ = O.prepare(root, root / "smoke", True, np.random.default_rng(2000), O.chapter18_records(runs, "smoke")); G["centre"] = G["pose"]["c"].copy()
    rows = np.nonzero(O.rows_for("static", 1, 0) & np.any([O.in_square(q) for q in sqs], 0))[0]; G["used"] = np.unique(G["s"][rows]); cached()
    res.update(sweeps=[int(G["used"].min()), int(G["used"].max()), len(G["used"])], region=[[int(x) for x in q] for q in sqs]); print("ready", round(time.time() - begin), "s", res["sweeps"], flush=True)
    todo = [(k, 0.02, 3100, False) for k in ("white", "slow")] + [(k, s, FIRST + d, True) for s, n in zip(sizes, ndraws) for d in range(n) for k in ("white", "slow")]
    done = {(r["kind"], r["s"], r["seed"], r["rescaled"]) for r in res["runs"]}
    with Pool(2) as pool:
        for q in todo:
            if q in done:
                continue
            if time.time() - begin > seconds:
                break
            t0 = time.time(); r = pool.map(one, [(q, sq) for sq in sqs], chunksize=1); share = [float(np.sum([x[i][0] for x in r]) / np.sum([x[i][1] for x in r])) for i in range(3)]
            res["runs"].append(dict(kind=q[0], s=q[1], seed=q[2], rescaled=q[3], **dict(zip(HOW, share)), realised_m=r[0][3][0], realised_deg=r[0][3][1], seconds=round(time.time() - t0, 1)))
            print(res["runs"][-1], flush=True); out.write_text(json.dumps(res, indent=1))
    t = json.loads((Path(__file__).resolve().parents[2] / "results/ch31/inject/smoke/inject.json").read_text())["table"]; first = {r["kind"]: r for r in res["runs"] if not r["rescaled"]}
    if len(first) == 2:
        gap = max(abs(first[k][h] - t[f"{k}|0.02|{m}"]["precision"]) for k in first for h, m in (("tsdf", "mean"), ("points", "points"))); res["K0"] = dict(largest_difference=gap, PASS=bool(gap < 1e-12))
    new = [r for r in res["runs"] if r["rescaled"]]
    res["K1"] = dict(PASS=bool(all(abs(r["realised_m"] / r["s"] - 1) < 1e-9 and abs(r["realised_deg"] / (10 * r["s"]) - 1) < 1e-9 for r in new)))
    res["summary"] = summary(res["runs"], sizes); out.write_text(json.dumps(res, indent=1)); print("K0", res.get("K0"), "K1", res["K1"]); print(json.dumps(res["summary"], indent=1)); print("left", len(todo) - len(res["runs"]))


if __name__ == "__main__":
    a = sys.argv; opt = lambda k, d: a[a.index(k) + 1] if k in a else d; sizes = [float(x) for x in opt("--sizes", "0.02,0.01,0.04").split(",")]
    n = [int(x) for x in opt("--draws", "20,20,20").split(",")]; main(a[1], a[2], n, sizes, float(opt("--seconds", "780")))
