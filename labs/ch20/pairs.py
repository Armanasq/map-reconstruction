"""Chapter 20: paired differences at every sweep (k = 1), from the lab's stored fusions.

    python -W error -m labs.ch20.pairs RUNS_DIR [--smoke]

Each method minus the baseline on the real returns, and each of conditions 2-4 minus condition 1, in precision and
recall at 5 cm, with the standard error of a paired bootstrap over the same 10 m blocks (2,000 draws, seed 2000;
200 in the smoke run). Checks, written before the first run:
 P1 (consistency with the lab) each map's precision and recall from the blocks equal obs.json's at k = 1 to 1e-12
 P2 (known answer) the baseline minus itself is 0 with standard error 0
Writes pairs.json next to obs.json.
"""
import json, pickle, sys
from pathlib import Path
import numpy as np

PAIRS = [("every", "real"), ("keyframes", "real"), ("huber", "real"), ("countfilter", "real"), ("real", "real"),
         ("walkers", "static"), ("bias", "static"), ("pose", "static")]


def blocks(jobs, name):
    fs = sorted(jobs.glob(f"{name}_*_1_0_*_0.pkl")); P, R = {}, {}
    assert len(fs) == 4, (name, len(fs))
    for f in fs:
        r = pickle.loads(f.read_bytes())
        for src, dst in ((r["prec"], P), (r["rec"], R)):
            for b, v in src.items():
                dst[b] = dst.get(b, 0) + np.asarray(v, float)
    return P, R


def main(runs, smoke):
    d = Path(runs) / "ch20" / "obs" / ("smoke" if smoke else "full"); obs = json.loads((d / "obs.json").read_text())
    names = sorted({n for p in PAIRS for n in p}); B = {n: blocks(d / "jobs", n) for n in names}
    keys = sorted({b for n in names for D in B[n] for b in D}); ix = {b: i for i, b in enumerate(keys)}
    rng = np.random.default_rng(2000); nb = 200 if smoke else 2000
    W = np.stack([np.bincount(x, minlength=len(keys)) for x in rng.integers(0, len(keys), (nb, len(keys)))])
    A = {}
    for n in names:
        for j, D in enumerate(B[n]):
            M = np.zeros((len(keys), 2))
            for b, v in D.items():
                M[ix[b]] += v
            A[n, j] = (M[:, 0].sum() / M[:, 1].sum(), (W @ M[:, 0]) / (W @ M[:, 1]))
    p1 = max(max(abs(A[n, 0][0] - obs["curves"][n]["precision"][-1]), abs(A[n, 1][0] - obs["curves"][n]["recall"][-1])) for n in names)
    res = dict(P1=dict(max_diff=float(p1), PASS=bool(p1 <= 1e-12)), pairs={})
    for a, b in PAIRS:
        res["pairs"][f"{a} - {b}"] = {m: dict(diff=float(A[a, j][0] - A[b, j][0]), se=float(np.std(A[a, j][1] - A[b, j][1], ddof=1)))
                                       for j, m in enumerate(("precision", "recall"))}
    z = res["pairs"]["real - real"]; res["P2"] = dict(PASS=bool(all(v["diff"] == 0 and v["se"] == 0 for v in z.values())))
    res["PASS"] = res["P1"]["PASS"] and res["P2"]["PASS"]
    (d / "pairs.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
