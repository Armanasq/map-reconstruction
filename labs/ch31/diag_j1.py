"""Second cause test for J1 of inject.py (smoke ratio 0.81; diag_j: H_n refuted, mean ratio over 20 seeds 1.055).

    python -W error -m labs.ch31.diag_j1 RUNS_DIR OUT.json [--smoke]

The observed mean squared displacement splits exactly into a translation term mean|t_s|^2, a rotation term
mean|(R_s - I)(p - c)|^2 and a cross term 2 mean t_s.(R_s - I)(p - c), each averaged over the sampled returns. Each is
compared with its hand prediction (3 s^2, 2 sigma_r^2 E|p - c|^2, 0) for the smoke seed 3100 and seeds 3200-3219.
Rule, written before running: the term whose observed / predicted ratio, averaged over the 21 seeds, is furthest from 1
(cross term: furthest from 0 relative to the total prediction) is named the cause; the decomposition must add up to
the observed total to 1e-9 relative (else the test itself is wrong).
Part 2 (--seeds N), rule written after part 1 (cause by its rule: rotation, mean ratio 1.041; but the per-seed ratio has
sd 0.075 over 60 sweeps): with N = 200 seeds, sampling of the 60 sweeps explains J1 (H_n2 supported) if the mean
total ratio is within 1 +- 0.02 and the smoke seed's 0.81 lies within the 1-99 % range of the 200 ratios; otherwise
refuted, and the rotation term is examined next.
Also reported: the share of the sampled returns held by the 5 sweeps with most returns (effective number of draws).
"""
import json, sys
from pathlib import Path

import numpy as np

import labs.ch15.accumulate as A
import labs.ch16.surfaces as M
import labs.ch20.obs as O
from labs.ch31 import inject as I


def main(runs, out, smoke):
    tag = "smoke" if smoke else "full"; root = Path(runs) / "ch20/obs"; k = 1 if smoke else 4; A.init(); M.init(root / tag)
    sqs, *_ = O.prepare(root, root / tag, smoke, np.random.default_rng(2000), O.chapter18_records(runs, tag))
    G = O.G; C = G["pose"]["c"]; nsw = len(C); in_reg = np.any([O.in_square(q) for q in sqs], 0)
    rows = np.nonzero(O.rows_for("static", k, 0) & in_reg)[0]
    sub = rows[np.random.default_rng(3101).choice(len(rows), min(len(rows), 2_000_000), replace=False)]
    Q0, _, _ = O.condition("static", sub); ok = np.isfinite(Q0[:, 0]); s_ = G["s"][sub][ok]; r = Q0[ok] - C[s_]
    n_s = np.bincount(s_, minlength=nsw); top5 = float(np.sort(n_s)[-5:].sum() / n_s.sum()); neff = float(n_s.sum() ** 2 / (n_s ** 2).sum())
    sr = np.radians(I.RDEG_PER_M * 0.02); pt, pr = 3 * 0.02 ** 2, 2 * sr ** 2 * (r ** 2).sum(1).mean(); rows_ = []
    for seed in [3100] + list(range(3200, 3200 + NSEED)):
        zt, zr = I.draws(nsw, seed); I.set_pose("white", 0.02, zt, zr, C); R, t = G["pose"]["R"][s_], G["pose"]["t"][s_]
        d_rot = np.einsum("nij,nj->ni", R, r) - r; Q1, _, _ = O.condition("pose", sub[ok]); tot = ((Q1 - Q0[ok]) ** 2).sum(1).mean()
        tt, rr, cr = (t ** 2).sum(1).mean(), (d_rot ** 2).sum(1).mean(), 2 * (t * d_rot).sum(1).mean()
        rows_.append(dict(seed=seed, total_ratio=float(tot / (pt + pr)), trans_ratio=float(tt / pt), rot_ratio=float(rr / pr), cross_rel=float(cr / (pt + pr)),
                          closure=float(abs(tt + rr + cr - tot) / tot)))
    m = {key: float(np.mean([x[key] for x in rows_])) for key in ("total_ratio", "trans_ratio", "rot_ratio", "cross_rel")}
    dev = dict(translation=abs(m["trans_ratio"] - 1), rotation=abs(m["rot_ratio"] - 1), cross=abs(m["cross_rel"]))
    tr = np.array([x["total_ratio"] for x in rows_[1:]]); lo, hi = np.percentile(tr, [1, 99])
    h2 = dict(seeds=len(tr), mean=float(tr.mean()), sd=float(tr.std()), p1=float(lo), p99=float(hi), supported=bool(abs(tr.mean() - 1) <= 0.02 and lo <= rows_[0]["total_ratio"] <= hi))
    res = dict(H_n2=h2, rows=rows_, mean=m, predicted=dict(trans_m2=pt, rot_m2=float(pr)), top5_share=top5, effective_draws=neff,
               closure_ok=bool(max(x["closure"] for x in rows_) < 1e-9), cause=max(dev, key=dev.get), deviation=dev)
    print(json.dumps({key: v for key, v in res.items() if key != "rows"}, indent=1)); print(json.dumps(rows_[0]))
    Path(out).write_text(json.dumps(res, indent=1))


NSEED = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 20

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--smoke" in sys.argv)
