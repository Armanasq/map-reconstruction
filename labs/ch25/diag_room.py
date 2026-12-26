"""Chapter 25: what is the false surface that the rule keeps in the simulated room? (check K1 of passes.py: 98.8 % removed, 99 % asked)

    python -W error -m labs.ch25.diag_room

Rule, written before running. H: the kept false surface stands where a person stopped at least 32 % of the beams that truly came there, or where
fewer than 3 beams went through, so that the data hold no evidence against it. The truth is counted from the simulation itself: for each kept
element, beams that ended on a person within 15 cm of its plane, against beams whose noise-free end lies more than 15 cm further. Supported if
at least 90 % of the kept false area is of this kind; otherwise the counting is at fault.
"""
import json
import numpy as np
from recon3d import passes as Q
import labs.ch25.passes as L

res, v = L.room(True); of, bad, ok, area, h, m = (v[x] for x in ("of", "bad", "ok", "area", "h", "m"))
left = bad & ok; e = np.unique(of[left]); ea = np.bincount(of[left], area[left], len(h))[e]
clean = v["o"] + v["r"][:, None] * v["u"]; ht, mt = Q.count(v["o"], clean, v["k"], v["c"], v["nrm"]); person = v["what"] == 2; hp, _ = Q.count(v["o"][person], clean[person], v["k"], v["c"], v["nrm"])
true = hp[e] / np.maximum(hp[e] + mt[e], 1); kind = (true >= 0.32) | (mt[e] < 3)
print(json.dumps(dict(ghost_removed=res["ghost_removed"], kept_m2=float(ea.sum()), elements=len(e), share_explained=float(ea[kind].sum() / ea.sum()), few_passes=float(ea[mt[e] < 3].sum() / ea.sum()), truly_stopped=float(ea[true >= .32].sum() / ea.sum()),
      hits=np.quantile(h[e], [.1, .5, .9]).tolist(), passes=np.quantile(m[e], [.1, .5, .9]).tolist(), hits_not_by_people=float((ht[e] - hp[e]).sum() / max(ht[e].sum(), 1)), speeds=[float(np.hypot(*w[1])) for w in v["walkers"]],
      off_walls=np.quantile(v["wall"][left], [.1, .5, .9]).tolist(), PASS_H=bool(ea[kind].sum() >= .9 * ea.sum()), room=res), indent=1))
