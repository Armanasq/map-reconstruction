"""Chapter 23: where do two fits of the same smoke data differ? Per-firing bound of each, summed by the materials a firing crosses.

    WORKERS=n python -W error -m labs.ch23.diag_basin GOOD.npz WORSE.npz OUT_JSON

A comparison, not a check. Known answer: the per-firing bounds of each fit, plus the prior and entropy of existence, add up
to the bound its run recorded (compared by eye with the run's record and printed here).
"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.special import expit
import labs.ch23.batch as M


def per_firing(a):
    idx, th, eps = a; out = []
    for f, c in zip(idx, M.crossings(M.G["o"][idx], M.G["u"][idx], th["d"])):
        js = np.array([x[0] for x in c], np.int64)
        if len(c) > M.MMAX:
            out.append((0.0, ())); continue
        zs, logp, _ = M.firing(c, M.G["obs"][f], th, False); q = np.prod(np.where(zs, eps[js], 1 - eps[js]), axis=1) if len(js) else np.ones(1); ok = q > 0
        out.append((float((q[ok] * logp[ok]).sum()), tuple(js.tolist())))
    return out


def main(good, worse, out):
    rng = np.random.default_rng(2300); P, off, tr, pl = M.scene(rng); o, u = M.firings(True); M._init(P, off, pl, o, u, None)
    obs = M.simulate(o, u, dict(d=tr["d"], lb=tr["lb"], lt=tr["lt"], **M.TRUTH), tr["z"], rng); W = int(os.environ.get("WORKERS", "6")); names = [p["name"] for p in P]; L, F = {}, {}
    with ProcessPoolExecutor(W, initializer=M._init, initargs=(P, off, pl, o, u, obs)) as pool:
        for k, f in (("good", good), ("worse", worse)):
            z = np.load(f); eps = z["eps"]; th = {q: (z[q] if z[q].ndim else float(z[q])) for q in z.files if q != "eps"}; F[k] = (th, eps)
            L[k] = [x for r in pool.map(per_firing, [(i, th, eps) for i in np.array_split(np.arange(len(obs)), 16 * W)]) for x in r]
            print(k, "bound", sum(x[0] for x in L[k]) + M.prior_entropy(eps), "existence part", M.prior_entropy(eps))
    g = defaultdict(lambda: [0.0, 0, 0]); per = np.zeros(len(tr["d"]))
    for (a, ja), (b, jb), e in zip(L["good"], L["worse"], obs):
        key = " > ".join(names[pl[j]] for j in ja) or "nothing"; g[key][0] += a - b; g[key][1] += 1
        if ja:
            per[ja[0]] += a - b
    rows = sorted(g.items(), key=lambda x: -abs(x[1][0]))
    for k, (d, n, _) in rows[:16]:
        print(f"{d:9.1f}  over {n:6d} firings  {k}")
    top = np.argsort(-np.abs(per))[:14]; (tg, eg), (tw, ew) = F["good"], F["worse"]; print("first elements with the largest difference: material, gain, then d (mm), log b, t, eps for truth | good | worse")
    for j in top:
        print(f"{names[pl[j]]:13s} {j:5d} {per[j]:8.1f} | {1e3*tr['d'][j]:6.1f} {tr['lb'][j]:6.2f} {expit(tr['lt'][j]):.2f} {tr['z'][j]:.0f} | {1e3*tg['d'][j]:6.1f} {tg['lb'][j]:6.2f} {expit(tg['lt'][j]):.2f} {eg[j]:.2f} | {1e3*tw['d'][j]:6.1f} {tw['lb'][j]:6.2f} {expit(tw['lt'][j]):.2f} {ew[j]:.2f}")
    Path(out).write_text(json.dumps(dict(groups={k: dict(gain=v[0], firings=v[1]) for k, v in rows}, per_first_element=per.tolist()), indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
