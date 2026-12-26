"""Chapter 25: why the block's scores differ from the earlier program's (check R1 of passes.py --smoke).

    SPIRES_ROOT=<dataset root> python -W error -m labs.ch25.diag_repro RUNS_DIR

Hypothesis, written before running: passes.py stores the sensor positions in 32 bits and tests the edge of the halo in 64, the earlier program the
other way round. Supported if the scores with 64-bit positions and the 32-bit edge equal .9283216577536612 / .920435123289878 to 1e-12.
Refuted: every variant gives .9283887401180669 / .9204174594774479. Second hypothesis, written before its run: the earlier program seeded the
random sample points with the text of NumPy integers, (np.int64(-4), np.int64(0)), and this one with (-4, 0), so the points differ. Supported if
that seed gives the earlier scores to 1e-12 in one of the variants.
"""
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np
import labs.ch25.passes as L
from labs.ch25.passes import A, C, F, G, M, W

M.TILE = C.SMOKE_M; SQ = (-4, 0); LO, HI = np.array(SQ) * 10 - F.HALO, (np.array(SQ) + 1) * 10 + F.HALO


def one(f):
    z = np.load(f); P, fl = z["P"], z["F"]; near = ((fl & 1) == 0) & np.all((P[:, :2] >= LO - .01) & (P[:, :2] < HI + .01), 1); return P[near], z["O"][z["G"][near]]


def scores(case):
    P, o = DATA; Q = P.astype(np.float32); T = Q if case[1] else P; m = np.all((T[:, :2] >= LO) & (T[:, :2] < HI), 1); o = o[m] if case[0] else o[m].astype(np.float32).astype(float); lo = np.array([-800, 0]); hi = lo + 200
    key, maps, n = C.fields(o, Q[m].astype(float), lo - 1, hi + 1); v, f = F.mesh(key, *maps["fade"], lo, hi); T = C.score(v, f, W.carried_by(v, f, key, n), SQ, C.seed(("real", "fade", 1, 0), tuple(np.int64(x) for x in SQ)))[0]; p, r, _ = C.rates(T); return case, int(m.sum()), float(p[L.TEN]), float(r[L.TEN])


if __name__ == "__main__":
    A.init()
    with ThreadPoolExecutor(8) as ex:
        r = list(ex.map(one, sorted((Path(sys.argv[1]) / "ch20/obs/full/chunks").glob("*.npz"))))
    DATA = tuple(np.concatenate([x[j] for x in r]) for j in (0, 1)); C.CORES = 8; L.survey([SQ], C.SMOKE_BLOCK_M)
    import multiprocessing as mp
    with ProcessPoolExecutor(2, mp_context=mp.get_context("fork")) as ex:
        for case, n, p, r in ex.map(scores, [(False, False), (True, True)]):
            print("64-bit positions", case[0], "32-bit edge", case[1], n, p, r, "equal" if abs(p - .9283216577536612) < 1e-12 and abs(r - .920435123289878) < 1e-12 else "differs")
