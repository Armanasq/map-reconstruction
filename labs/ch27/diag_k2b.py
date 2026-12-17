"""Second cause test for check K2 of register.py.

    python -W error -m labs.ch27.diag_k2b OUT_JSON

Hypothesis H2: the reference relative pose at 0.1 s carries independent per-sweep error, because the dataset made
each reference pose by its own ICP registration of that sweep to the survey (Tao et al. 2025, p. 9), while two
consecutive sweeps registered to each other share almost all of their geometry.
Rule, written before running: 40 triples of sweeps (i, i+1, i+2) spread over the walk, p2l from the reference guess
(settings of register.py). Triangle inconsistency: the rotation of T(i+1->i+2) T(i->i+1) against T(i->i+2).
H2 is supported if (a) the median triangle inconsistency is below 0.09 deg, a third of the 0.27 deg median
disagreement with the reference found by diag_k2, and (b) the median disagreement with the reference at k = 2 is
within 30 % of the median at k = 1 (independent per-pose error does not grow with separation); refuted otherwise.
Result: refuted by (a). Median triangle inconsistency 0.215 deg; disagreement with the reference 0.287 deg at k = 1
and 0.297 deg at k = 2, so (b) held. The p2l estimates are themselves inconsistent at the size of the disagreement.

Hypothesis H3 (same script, --iters 500): p2l stops before convergence at 60 iterations. Rule, written before
running: supported if with 500 iterations (all else unchanged) the median triangle inconsistency falls below
0.09 deg; refuted otherwise. Run with --iters 500.
Result: refuted. Every number identical to the 60-iteration run: p2l had converged.

Hypothesis H4 (--maxd 0.3): correspondences up to 1 m pair points of different surfaces and bias the minimum.
Hypothesis H5 (--vox 0.05): 0.2 m voxel downsampling gives the two sweeps different samples of one surface.
Rule for each, written before running (both from the reference guess, all else unchanged): supported if the median
triangle inconsistency falls below 0.09 deg; refuted otherwise.
Results: both refuted. H4: triangle 0.298 deg; H5: 0.187 deg. H6 in diag_k2c.py.
"""
import json, sys
import numpy as np
from scipy.spatial.transform import Rotation

from labs.ch27 import register as R
from recon3d import spires as SP


def ang(T):
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(T[:3, :3]).as_rotvec())))


def main(out):
    if "--iters" in sys.argv:
        R.ITERS = int(sys.argv[sys.argv.index("--iters") + 1])
    if "--maxd" in sys.argv:
        R.MAXD = float(sys.argv[sys.argv.index("--maxd") + 1])
    if "--vox" in sys.argv:
        R.VOX = float(sys.argv[sys.argv.index("--vox") + 1])
    R._init(); n = len(R._G["sw"])
    ok = [i for i in range(n - 2) if np.isfinite(SP.interp(R._G["ts"], R._G["T"], [R._G["sw"].t[i], R._G["sw"].t[i + 2]])).all()]
    src = [ok[int(j)] for j in np.linspace(0, len(ok) - 1, 42)[1:-1]]; rows = []
    for i in src:
        c, G = zip(*[R.sweep(i + d) for d in range(3)]); C = [R.cloud(p, R.VOX) for p in c]
        ref = lambda a, b: np.linalg.inv(G[b]) @ G[a]
        T = {(a, b): R.local("p2l", C[a], C[b], ref(a, b)) for a, b in ((0, 1), (1, 2), (0, 2))}
        rows.append(dict(i=i, tri_deg=ang(np.linalg.inv(T[0, 2]) @ T[1, 2] @ T[0, 1]),
                         k1_deg=ang(np.linalg.inv(ref(0, 1)) @ T[0, 1]), k1b_deg=ang(np.linalg.inv(ref(1, 2)) @ T[1, 2]),
                         k2_deg=ang(np.linalg.inv(ref(0, 2)) @ T[0, 2])))
        print(rows[-1], flush=True)
    med = lambda k: float(np.median([r[k] for r in rows]))
    k1 = float(np.median([r[k] for r in rows for k in ("k1_deg", "k1b_deg")]))
    res = dict(iters=R.ITERS, maxd=R.MAXD, vox=R.VOX, rows=rows, median_triangle_deg=med("tri_deg"), median_k1_deg=k1, median_k2_deg=med("k2_deg"))
    res["supported"] = bool(res["median_triangle_deg"] < 0.09 and abs(res["median_k2_deg"] / k1 - 1) <= 0.3)
    print({k: v for k, v in res.items() if k != "rows"})
    with open(out, "w") as fh:
        fh.write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])                                                     # OUT_JSON [--iters N]
