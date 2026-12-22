"""Chapter 31: J1 written so that correct code passes and wrong code fails.

    python -W error -m labs.ch31.diag_j1c RUNS_DIR OUT_JSON

J1 compares one draw of 60 sweeps with its expectation and allows 2 %. The ratio scatters by 9 % from seed to seed, so correct code
passes for one seed in five. A check has to be written against the scatter of what it checks.

J1b, written before its run, on seeds that no earlier test used (5000 to 5399): the mean ratio over 400 seeds lies within 3 standard errors
of 1, and the check can see a mistake: with the rotation part scaled by 0.9 in the prediction (a 10 % error in one term) the same test must fail.
Passing J1b does not turn J1 into a pass. It decides whether the injection is right, which is what J1 was for.
"""
import json, sys
from pathlib import Path
import numpy as np
from labs.ch31 import diag_j1 as D, inject as I


def main(runs, out):
    import labs.ch15.accumulate as A, labs.ch16.surfaces as M, labs.ch20.obs as O
    root = Path(runs) / "ch20/obs"; A.init(); M.init(root / "smoke"); sqs, *_ = O.prepare(root, root / "smoke", True, np.random.default_rng(2000), O.chapter18_records(runs, "smoke"))
    G = O.G; C = G["pose"]["c"]; rows = np.nonzero(O.rows_for("static", 1, 0) & np.any([O.in_square(q) for q in sqs], 0))[0]
    sub = rows[np.random.default_rng(3101).choice(len(rows), min(len(rows), 200_000), replace=False)]; Q0, _, _ = O.condition("static", sub); ok = np.isfinite(Q0[:, 0]); r = Q0[ok] - C[G["s"][sub][ok]]
    sr = np.radians(I.RDEG_PER_M * 0.02); pt, pr = 3 * 0.02 ** 2, float(2 * sr ** 2 * (r ** 2).sum(1).mean()); tot = []
    for seed in range(5000, 5400):
        I.set_pose("white", 0.02, *I.draws(len(C), seed), C); Q1, _, _ = O.condition("pose", sub[ok]); tot.append(((Q1 - Q0[ok]) ** 2).sum(1).mean())
    tot = np.array(tot); se = lambda p: tot.std(ddof=1) / p / np.sqrt(len(tot)); good, bad = pt + pr, pt + 0.9 * pr
    res = dict(seeds=len(tot), mean_ratio=float(tot.mean() / good), se=float(se(good)), z=float((tot.mean() / good - 1) / se(good)), z_with_a_10_percent_mistake=float((tot.mean() / bad - 1) / se(bad)), share_of_seeds_within_2_percent=float(np.mean(np.abs(tot / good - 1) <= 0.02)))
    res["J1b"] = bool(abs(res["z"]) <= 3 and abs(res["z_with_a_10_percent_mistake"]) > 3); Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
