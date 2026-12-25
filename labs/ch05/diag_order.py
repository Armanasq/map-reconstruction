"""Chapter 5: why check N2 of labs/ch05/knn.py fails in one small run (1.27, demanded 1.3) and passed in another (1.43).

    python -W error -m labs.ch05.diag_order CH01_RUN OUT_JSON [--smoke]            (--smoke: 2 repeats in place of 15). Linux, needs taskset's call

Hypothesis H_cache: the order of the points matters when they do not fit into the processor's shared cache. The small run ends at 300,000 points,
7.2 MB of coordinates, about one L3 cache of the course machine (8 MB for three cores), so they nearly fit when nothing else runs. A program
that uses the same cache pushes them out, and then the order counts.
Test: the ratio of build times, shuffled over file order, at 300,000 points on one fixed core, median of 15 pairs taken in turns:
  alone; with two programs that keep reading 64 MB each on the two other cores of the same L3; with the same two on cores of another L3.
Rule, written before the run. Supported: below 1.3 alone, at least 1.3 with company on the same L3, and with company on another L3 nearer to
the first than to the second. The third condition separates the cache from the memory bus and the clock, which all cores share.
Refuted: the company on the same L3 does not raise the ratio by at least 0.1. Anything else: not decided.
Also reported, without a rule: the ratio alone for 100,000 to 10,000,000 points.
"""
import json, multiprocessing as mp, os, sys, time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from recon3d.runrec import RunRecord


def l3(cpu):
    """The processors that share the L3 cache of cpu, one per core, cpu's own core left out."""
    base, out = Path("/sys/devices/system/cpu"), []
    def cpus(text): return [n for part in text.strip().split(",") for a, b in [(part.split("-") * 2)[:2]] for n in range(int(a), int(b) + 1)]
    for c in cpus((base / f"cpu{cpu}/cache/index3/shared_cpu_list").read_text()):
        twins = cpus((base / f"cpu{c}/topology/thread_siblings_list").read_text())
        if cpu not in twins and c == min(twins):
            out.append(c)
    return out


def reader(cpu, ready):
    os.sched_setaffinity(0, {cpu}); a = np.ones(8_000_000); ready.release()
    while True:
        a.sum()


def seconds(p):
    s = time.process_time(); cKDTree(p); return time.process_time() - s


def ratios(x, n, repeats, rng):
    out = []
    for _ in range(repeats):
        pick = np.sort(rng.choice(len(x), n, replace=False)); a, b = x[pick], x[rng.permutation(pick)]; out.append(seconds(b) / seconds(a))
    return out


def company(cpus, job):
    ready = mp.Semaphore(0); procs = [mp.Process(target=reader, args=(c, ready), daemon=True) for c in cpus]
    for p in procs: p.start()
    for p in procs: ready.acquire()
    try:
        return job()
    finally:
        for p in procs: p.terminate(); p.join()


def main(ch01, out, smoke):
    src, out = Path(ch01) / "tls.npz", Path(out); out.parent.mkdir(parents=True, exist_ok=True); cpu, far = 3, 6; reps = 2 if smoke else 15
    with RunRecord(out.parent, dict(smoke=smoke, cpu=cpu, repeats=reps), [src]):
        x = np.load(src)["xyz"].astype(np.float64); os.sched_setaffinity(0, {cpu}); rng = np.random.default_rng(0); same = l3(cpu)[:2]; other = l3(far)[:2]
        assert len(same) == len(other) == 2 and not set(same) & set(other)
        run = lambda: ratios(x, 300_000, reps, rng)
        r = dict(cpu=cpu, same_l3=same, other_l3=other, alone=run(), same=company(same, run), other=company(other, run), alone_again=run())
        m = {k: float(np.median(r[k])) for k in ("alone", "same", "other", "alone_again")}; r["median"] = m
        r["H_cache"] = "refuted" if m["same"] - m["alone"] < 0.1 else "supported" if m["alone"] < 1.3 <= m["same"] and abs(m["other"] - m["alone"]) < abs(m["other"] - m["same"]) else "not decided"
        r["by_size"] = {str(n): float(np.median(ratios(x, n, 2 if smoke else 5, rng))) for n in (100_000, 1_000_000, *(() if smoke else (3_000_000, 10_000_000)))}
        out.write_text(json.dumps(r, indent=1)); print(json.dumps({k: r[k] for k in ("same_l3", "other_l3", "median", "H_cache", "by_size")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--smoke" in sys.argv)
