"""Chapter 23, cause test for J0c of joint.py: which firings tell the common shift of b, c and all offsets from no shift at all?

    python -W error -m labs.ch23.diag_null OUT_JSON

The shift (b + x, c + x, every d + x/(1 + kappa)) leaves the mean range of every single element unchanged. J0c asked for
less than 1e-3 of the information that c alone has, and 0.032 came out.

H_merge, written before the run: the rest comes from echoes merged of two pulses on surfaces met at different angles (hedge
and ground, wall and ground). Such a peak moves by a weighted mean of the two shifts while the range error uses the angle
of the nearer pulse. Supported if firings that cross two existing elements of different planes less than 8 pulse widths
apart hold more than 90 % of the information along the shift, refuted below 50 %. Printed besides: what the firings with
at most one existing element hold (only the 1/r^2 law and the foreground positions can act there).
Result: refuted, 20 % in 3,309 firings; firings with at most one existing element hold 74 %.

H_ray, written after that result and before its run: at a flat angle the few sub-rays that hit an element have another
1/cos than the central ray. The program moves the range by the mean 1/cos of the sub-rays that hit and takes the range error
from the central ray, so the two parts of the shift do not cancel. Supported if the information along the shift falls by more
than half when the range error uses the sub-rays' mean as well, refuted if it falls by less than 10 %.
Result: refuted, it falls by 0.04 %.

H_fore, written after that result and before its run: a foreground object stands at one of 8 fixed shares of the way to the
first element, facing the sensor. Its echo has no incidence term, so the shift moves its mean range by b's part and not by
c's: the 8 places act as a ruler that tells b from c. Estimate by hand: 5 % of 57,600 firings, half the way, 1/cos about 2,
noise 15 mm give 2,880 (1/0.015)^2 = 1.3e7 per m^2 against 1.0e7 found. Supported if the firings that are more likely than
not to hold a foreground echo (posterior above 0.5) have more than 70 % of the information along the shift, refuted below 40 %.
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from labs.ch23 import batch as B, joint as J, quick as Q


def main(out):
    P, tr, pl, th, obs = Q.small_scene(); nE = len(pl); z = tr["z"]; n = len(obs)
    with ThreadPoolExecutor(4) as pool:
        A = J.scores(pool, th, z.astype(float))
    v = np.zeros(A.shape[1]); v[0:3 * nE:3] = 1 / (1 + th["kap"]); v[3 * nE + 1] = v[3 * nE + 2] = 1.0; q = (A @ v) ** 2
    st, js, msk, s, r, dd, cs = Q.cross(0, n, th["d"]); one = np.zeros(n, bool); merge = np.zeros(n, bool)
    for f in range(n):
        x = np.arange(st[f], st[f + 1]); x = x[z[js[x]]]; one[f] = len(x) <= 1
        merge[f] = any(pl[js[a]] != pl[js[b]] and abs(r[a] - r[b]) < 8 * B.SP for i, a in enumerate(x) for b in x[i + 1:])
    c0 = Q.cross; Q.cross = lambda *a: (lambda t: (*t[:6], 1 / np.abs(t[5])))(c0(*a))        # cos of incidence := 1 / mean(1/cos)
    with ThreadPoolExecutor(4) as pool:
        A2 = J.scores(pool, th, z.astype(float))
    Q.cross = c0; q2 = (A2 @ v) ** 2; fall = 1 - float(q2.sum() / q.sum())
    pf = th["pf"]; fg = np.asarray(A[:, 3 * nE + 4].todense()).ravel() * pf * (1 - pf) + pf > 0.5; w = float(q[fg].sum() / q.sum())
    m = float(q[merge].sum() / q.sum())
    res = dict(firings=n, information=float(q.sum()), se_mm=1e3 / float(np.sqrt(q.sum())), merged=dict(firings=int(merge.sum()), share=m), at_most_one=dict(firings=int(one.sum()), share=float(q[one].sum() / q.sum())),
               ten_largest_firings=float(np.sort(q)[-10:].sum() / q.sum()), H_merge="supported" if m > 0.9 else "refuted" if m < 0.5 else "undecided",
               same_cos=dict(information=float(q2.sum()), fall=fall), H_ray="supported" if fall > 0.5 else "refuted" if fall < 0.1 else "undecided",
               foreground=dict(firings=int(fg.sum()), share=w), H_fore="supported" if w > 0.7 else "refuted" if w < 0.4 else "undecided")
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
