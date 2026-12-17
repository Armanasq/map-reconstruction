"""Cause test for Chapter 23's frozen element blocks.

    python -W error -m labs.ch23.diag_block OUT_JSON

Observation (truth-start run, CH23_START=truth): in all three iterations the offset block and the backscatter /
transmittance block were rejected at every halving, so no element moved, although the start is not the maximum.

Hypothesis: batch.mstep solves the joint 3 x 3 BHHH system of each element and then applies only the components of
the block being moved. The projection of a joint Newton step onto a block is not an ascent direction for that block.

Rule, written before running, on the smoke firings at the true parameters (existence 0.99 / 0.01):
 supported if (1) for the "lbt" block more than 10 % of the elements with information have g_b . dx_b < 0 under the
 projected joint step, and none under the block's own solve dx_b = B_bb^-1 g_b; and (2) the block's own step, halved at
 most 8 times as in batch.py, raises the bound where the projected step (8 halvings) does not
 refuted if (1) fails, or if both steps are rejected at every halving
Result: refuted. lbt: 5.0 % of elements negative under the projected step (rule: above 10 %); the projected step was
accepted at 5 halvings (gain 34), the block's own at 4 (gain 55). d: projected rejected at 8 halvings, block's own
accepted at 6 (gain 2.5).
Second test (--after-eps), rule written before running: hypothesis "the rejections in the truth-start run come from
the existence step that precedes the blocks". Supported if, after one batch eps_step from 0.99 / 0.01, the projected
lbt step is rejected at all 8 halvings (as in the run) while it is accepted before it (first test); refuted otherwise.
Result: supported. After one eps step (median eps 0.9997, extremes 1e-305 and 1.0) the projected lbt step was
rejected at all 8 halvings; the block's own solve was accepted at 5 halvings (gain 10.5). The d block was rejected
under both. (The "supported" line the script prints applies the first rule only.)
"""
import json, sys
import numpy as np

from labs.ch23 import batch as B
from labs.ch23 import fast as F


def block_step(th, S, step, keys):
    new = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in th.items()}
    idx = [("d", "lb", "lt").index(k) for k in keys]
    Bb = S["B"][:, idx][:, :, idx] + 1e-9 * np.eye(len(idx)); gb = S["g"][:, idx]
    dx = np.linalg.solve(Bb, gb[..., None])[..., 0]
    seen = S["B"][:, 0, 0] + S["B"][:, 1, 1] + S["B"][:, 2, 2] > 0
    for c, k in enumerate(keys):
        new[k] = th[k] + step * np.where(seen, dx[:, c], 0.0)
    for k, cap in (("d", 0.05), ("lb", 1.0), ("lt", 2.0)):
        new[k] = th[k] + np.clip(new[k] - th[k], -cap, cap)
    return new, dx


def main(out):
    rng = np.random.default_rng(2300)
    P, off, tr, pl = B.scene(rng); o, u = B.firings(True); B._init(P, off, pl, o, u, None)
    th = dict(d=tr["d"], lb=tr["lb"], lt=tr["lt"], **B.TRUTH)
    obs = B.simulate(o, u, th, tr["z"], rng); B._init(P, off, pl, o, u, obs)
    eps = np.where(tr["z"], 0.99, 0.01); n = len(obs)
    E = lambda t: F.chunk(0, n, t, eps, True)
    S = E(th)
    if "--after-eps" in sys.argv:
        eps, _, he = F.eps_step(S["tables"], eps, S["reach"] > 0); S = E(th)
        print("eps step halvings", he, "eps quantiles", np.quantile(eps, [0, 0.01, 0.5, 0.99, 1]).tolist(), flush=True)
    L0 = S["L"] + B.prior_entropy(eps)
    seen = S["B"][:, 0, 0] + S["B"][:, 1, 1] + S["B"][:, 2, 2] > 0
    res = dict(L0=L0, elements_with_information=int(seen.sum()))
    for part, keys in (("lbt", ("lb", "lt")), ("d", ("d",))):
        idx = [("d", "lb", "lt").index(k) for k in keys]
        dxj = np.linalg.solve(S["B"] + 1e-9 * np.eye(3), S["g"][..., None])[..., 0][:, idx]
        _, dxb = block_step(th, S, 1.0, keys)
        gb = S["g"][:, idx]
        neg_j = int(((gb * dxj).sum(1) < 0)[seen].sum()); neg_b = int(((gb * dxb).sum(1) < -1e-12)[seen].sum())
        r = dict(projected_negative=neg_j, block_negative=neg_b, share_projected_negative=neg_j / max(int(seen.sum()), 1))
        for name, fn in (("projected", lambda st: B.mstep(th, S, st, part)), ("block", lambda st: block_step(th, S, st, keys)[0])):
            st = 1.0; acc = None
            for h in range(B.HALV):
                L2 = E(fn(st))["L"] + B.prior_entropy(eps)
                if L2 >= L0:
                    acc = dict(halvings=h, gain=L2 - L0); break
                st /= 2
            r[name] = acc
        res[part] = r
        print(part, json.dumps(r), flush=True)
    l = res["lbt"]
    res["supported"] = bool(l["share_projected_negative"] > 0.10 and l["block_negative"] == 0 and l["block"] is not None and l["projected"] is None)
    print("supported", res["supported"])
    with open(out, "w") as fh:
        fh.write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")][0])
