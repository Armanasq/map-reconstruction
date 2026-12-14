"""Cause test for the failed acceptance test F1 of Figure 1.2 (mesh further from the survey than its own returns).

    SPIRES_ROOT=<dataset root> python -m labs.ch01.diag_facade RUN_DIR

Splits the mesh vertices of facade.py by the occupancy evidence of their 10 cm cell (log-odds > 0: occupied, < 0: rays
passed through it more often than they ended in it, = 0: no evidence) and reports each class's distance to the full 1 cm
survey. Locates the vertices more than 50 cm from the survey, and the returns on the TSDF slice that have no survey point
near them. Heights are given above the ground, measured as the median height of the survey in front of the façade.
Writes RUN_DIR/diag_facade.json.

Bookkeeping (must hold, else the numbers are not about the figure): the classes add up to every vertex, and the median
over all vertices reproduces F1's mesh median in fig/facade.json.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from recon3d import spires as S
from labs.ch01 import facade as F
from labs.ch01.build_data import load_tls


def main(run):
    run = Path(run); off = np.load(run / "tls.npz")["offset"]; n = len(S.Sweeps("kb04"))
    with Pool(20) as pool:
        parts = [r for r in pool.map(F.gather, [(a, min(a + 170, n), 1, off) for a in range(0, n, 170)]) if r is not None]
    o = np.concatenate([q[0] for q in parts]); p = np.concatenate([q[1] for q in parts])
    L = F.occupancy(o, p)
    m = np.load(run / "fig/facade_mesh.npz"); vs = m["verts"].astype(np.float64)
    cn = np.array([[a, b, h] for a in (F.LO[0] - 1, F.HI[0] + 1) for b in (F.LO[1] - 1, F.HI[1] + 1) for h in (F.LO[2] - 1, F.HI[2] + 1)])
    wc = np.c_[F.C0[0] + cn[:, 0] * F.E_ALONG[0] + cn[:, 1] * F.N_OUT[0], F.C0[1] + cn[:, 0] * F.E_ALONG[1] + cn[:, 1] * F.N_OUT[1], cn[:, 2] + F.Z0] + off
    tf = F.to_frame(load_tls(wc.min(0), wc.max(0))[0], off); tf = tf[np.all((tf >= F.LO - 1) & (tf <= F.HI + 1), 1)]
    tree = cKDTree(tf)
    e = tree.query(vs, distance_upper_bound=0.5, workers=-1)[0]
    near = (np.abs(tf[:, 0]) < 3) & (tf[:, 1] > 1.0) & (tf[:, 1] < 3.5)
    ground = float(np.median(tf[near, 2]))

    ko = np.clip(np.floor((vs - F.LO) / F.VO).astype(int), 0, np.array(L.shape) - 1); lv = L[tuple(ko.T)]
    cls = {"occupied": lv > 0, "free evidence": lv < 0, "no evidence": lv == 0}
    out = {"vertices": int(len(vs)), "ground_h_m": ground, "slice_h_above_ground_m": 3.0 - ground, "classes": {}}
    for k, c in cls.items():
        ek = e[c]; f = np.isfinite(ek)
        out["classes"][k] = dict(share=float(c.mean()), count=int(c.sum()),
                                 median_cm_within_50cm=float(np.median(ek[f]) * 100) if f.any() else None,
                                 share_beyond_50cm=float((~f).mean()) if len(ek) else None)
    far = ~np.isfinite(e); hv = vs[:, 2] - ground
    walk = (vs[:, 1] > 0.6) & (hv > 0.3) & (hv < 2.2)
    out["far"] = dict(share_of_vertices=float(far.mean()), share_in_front_0_3_to_2_2m=float(walk[far].mean()),
                      share_free_evidence=float((lv[far] < 0).mean()))
    # returns on the slice (h = 3.0 +- 5 cm) more than 1.2 m in front of the wall, left of the bush (a < 2.5 m):
    # how many have no survey point within 50 cm
    ib = np.all((p >= F.LO) & (p <= F.HI), 1); pr = p[ib].astype(np.float64)
    sl = (np.abs(pr[:, 2] - 3.0) < 0.05) & (pr[:, 1] > 1.2) & (pr[:, 0] < 2.5)
    es = tree.query(pr[sl], distance_upper_bound=0.5, workers=-1)[0]
    out["slice_returns_in_front"] = dict(count=int(sl.sum()), share_no_survey_within_50cm=float((~np.isfinite(es)).mean()))

    total = sum(v["count"] for v in out["classes"].values())
    f1 = json.loads((run / "fig/facade.json").read_text())["F1"]["mesh_median_cm"]
    out["bookkeeping"] = dict(classes_sum=total, mesh_median_cm=float(np.median(e[np.isfinite(e)]) * 100), facade_F1_mesh_median_cm=f1,
                              PASS=bool(total == len(vs) and abs(np.median(e[np.isfinite(e)]) * 100 - f1) < 1e-6))
    (run / "diag_facade.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
