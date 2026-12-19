"""Follow-up to diag_b2.py: are sub-rays on cell edges at the fit's start (every offset 0) a chance event?

Rule, written before running: count sub-ray memberships per material with every element at d = 0, -1e-6 and +1e-6 m
(smoke scene). If the totals differ by more than 10 the effect is systematic at d = 0; otherwise chance.
Result: systematic. 164,883 memberships at d = 0; stone wall -52 on both sides, front hedge layer -34 on the minus
side, every other material unchanged; at the true offsets a -1e-6 m move changes none. Why sub-rays lie exactly on
cell edges at d = 0 was not tested.

    python -W error -m labs.ch23.diag_edge
"""
import numpy as np
from labs.ch23 import batch as B
rng = np.random.default_rng(2300); P, off, tr, pl = B.scene(rng); o, u = B.firings(True); B._init(P, off, pl, o, u, None)
nE = len(tr["d"]); names = [p["name"] for p in P]
def members(d):
    cr = B.crossings(o, u, d); cnt = np.zeros(nE, int)
    for c in cr:
        for x in c: cnt[x[0]] += int(x[1].sum())
    return cnt
c0 = members(np.zeros(nE)); cm = members(np.full(nE, -1e-6)); cp = members(np.full(nE, 1e-6))
print("sub-ray memberships at d=0:", c0.sum(), " d=-1e-6:", cm.sum(), " d=+1e-6:", cp.sum())
for k in range(len(P)):
    s = pl == k; print("%-12s 0: %7d  -: %+d  +: %+d" % (names[k], c0[s].sum(), cm[s].sum() - c0[s].sum(), cp[s].sum() - c0[s].sum()))
ct = members(tr["d"]); ctm = members(tr["d"] - 1e-6); print("at the true offsets:", ct.sum(), " minus 1e-6:", ctm.sum() - ct.sum())
