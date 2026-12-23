"""Chapter 5: build and query time of the k-d tree against the number of points and their order in memory.

    python -W error -m labs.ch05.knn CH01_RUN OUT_DIR [--smoke]              (--smoke: 100,000 and 300,000 points)

labs/ch05/geometry.py timed one build per size, by the wall clock, and found 7.40 s for 10,000,000 points and 5.0 s for all 15,658,781.
More points cannot need less work. Its smaller sets were random samples in random order, the whole survey was in the order of its file, where
neighbours in space are mostly neighbours in memory. Here every size is built from the same sample twice, in file order and shuffled, five
times each; the smallest processor time counts, which other programs on the machine disturb least.

Checks, written before the first run:
 N1 (known answer) the distances of 100 queries equal the minimum over all points, bit for bit, for the largest tree in either order.
 N2 (cause) shuffled, the largest set takes at least 1.3 times as long to build as in file order.
 N3 shuffled, build time rises with every size; the whole survey takes longer than 10,000,000 points.
If N2 fails, the order does not explain the table and the table goes.
Reported: seconds per N log2 N, and the query time for the same 1,000 places near survey points, five repeats, smallest.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d.runrec import RunRecord

REPEATS = 5


def best(f):
    t = []
    for _ in range(REPEATS):
        s = time.process_time(); r = f(); t.append(time.process_time() - s)
    return min(t), max(t), r


def main(ch01, out, smoke=False):
    out = Path(out) / ("smoke" if smoke else "full"); src = Path(ch01) / "tls.npz"
    with RunRecord(out, dict(repeats=REPEATS, smoke=smoke), [src]) as rec:
        x = np.load(src)["xyz"].astype(np.float64); rng = np.random.default_rng(0)
        q = x[rng.choice(len(x), 1000, replace=False)] + rng.uniform(-0.1, 0.1, (1000, 3))
        sizes = [100_000, 300_000] if smoke else [100_000, 1_000_000, 10_000_000, len(x)]; rows = []; exact = []
        for n in sizes:
            pick = np.sort(rng.choice(len(x), n, replace=False)) if n < len(x) else np.arange(n)      # in the order of the file
            row = dict(n=int(n))
            for name, order in (("file", pick), ("shuffled", rng.permutation(pick))):
                p = x[order]; b, worst, tree = best(lambda: cKDTree(p)); qt, _, (d, _) = best(lambda: tree.query(q, workers=1))
                row[name] = dict(build_s=b, build_slowest_s=worst, ns_per_n_log2n=b / (n * np.log2(n)) * 1e9, query_us=qt / len(q) * 1e6)
                if n == sizes[-1]:
                    exact.append(all(np.sqrt(((p - q[i]) ** 2).sum(1).min()) == d[i] for i in range(100)))
                print(n, name, row[name], flush=True)
            rows.append(row)
        ratio = rows[-1]["shuffled"]["build_s"] / rows[-1]["file"]["build_s"]; sh = [r["shuffled"]["build_s"] for r in rows]
        res = dict(rows=rows, N1=dict(exact=exact, PASS=all(exact)), N2=dict(ratio=ratio, PASS=ratio >= 1.3), N3=dict(build_s=sh, PASS=sorted(sh) == sh))
        res["PASS"] = all(res[k]["PASS"] for k in ("N1", "N2", "N3")); rec.extra["PASS"] = res["PASS"]
        (out / "knn.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("N1", "N2", "N3", "PASS")}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--smoke" in sys.argv)
