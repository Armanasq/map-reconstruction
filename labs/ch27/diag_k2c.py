"""Third cause test for check K2 of register.py (after H1-H5, see diag_k2.py and diag_k2b.py).

    python -W error -m labs.ch27.diag_k2c OUT_JSON

Hypothesis H6: the inconsistency comes from the inputs, not from ICP. Each sweep is de-skewed with reference poses
(20 Hz, each an independent registration to the survey), so per-pose error bends every sweep differently, and
registrations of differently bent clouds do not compose.
Rule, written before running: 40 triples of consecutive VILENS-SLAM clouds (processed/vilens-slam/undist-clouds.zip:
raw sweeps de-skewed by VILENS's own odometry, base frame, about 1 s apart), and as a control the reference-de-skewed
sweeps nearest the same times. p2l with register.py's settings, each pair started from the reference relative pose.
H6 is supported if the median triangle inconsistency is below 0.09 deg on the VILENS clouds and at least 0.15 deg on
the control; refuted otherwise.
Result: refuted. Triangle 0.248 deg on the VILENS clouds, 0.224 deg on the control.
Conclusion of the chain (H1-H6): the triangle inconsistency of p2l stays at 0.19-0.30 deg whatever the iterations,
correspondence distance, voxel size or de-skewing, so it belongs to pairwise registration of these sweeps itself. It
has the size of the disagreement with the reference (0.27-0.29 deg over 40 pairs), which is therefore mostly the
registration's own random error. The smoke's 0.51 deg came from 4 pairs. K2 stays failed in the smoke run; the full
run (60 pairs) decides it under the unchanged criterion.
"""
import json, re, sys, zipfile
import numpy as np

from labs.ch27 import register as R
from labs.ch27.diag_k2b import ang
from recon3d import spires as SP
from recon3d.pcd import read_pcd, xyz


def main(out):
    R._init(); z = zipfile.ZipFile(SP.seq_dir(R.KEY) / "processed/vilens-slam/undist-clouds.zip")
    names = sorted(n for n in z.namelist() if n.endswith(".pcd"))
    tv = np.array([int(a) + int(b) * 1e-9 for a, b in (re.search(r"cloud_(\d+)_(\d+)\.pcd", n).groups() for n in names)])
    Gv = SP.interp(R._G["ts"], R._G["T"], tv)                             # base pose at each VILENS cloud's time
    ok = [j for j in range(len(names) - 2) if np.isfinite(Gv[j:j + 3]).all()]
    src = [ok[int(x)] for x in np.linspace(0, len(ok) - 1, 42)[1:-1]]; rows = []
    for j in src:
        rr = {}
        for kind in ("vilens", "control"):
            C, G = [], []
            for d in range(3):
                if kind == "vilens":
                    p = xyz(read_pcd(z.read(names[j + d]))).astype(np.float64); r = np.linalg.norm(p, axis=1)
                    C.append(R.cloud(p[np.isfinite(r) & (r >= 1) & (r <= 60)], R.VOX)); G.append(Gv[j + d])
                else:
                    i = int(np.argmin(np.abs(R._G["sw"].t - tv[j + d]))); p, g = R.sweep(i); C.append(R.cloud(p, R.VOX)); G.append(g)
            ref = lambda a, b: np.linalg.inv(G[b]) @ G[a]
            T = {(a, b): R.local("p2l", C[a], C[b], ref(a, b)) for a, b in ((0, 1), (1, 2), (0, 2))}
            rr[kind] = dict(tri_deg=ang(np.linalg.inv(T[0, 2]) @ T[1, 2] @ T[0, 1]), k1_deg=ang(np.linalg.inv(ref(0, 1)) @ T[0, 1]))
        rows.append(dict(j=j, **{f"{k}_{m}": v for k, d in rr.items() for m, v in d.items()})); print(rows[-1], flush=True)
    med = lambda k: float(np.median([r[k] for r in rows]))
    res = dict(rows=rows, vilens_triangle_deg=med("vilens_tri_deg"), control_triangle_deg=med("control_tri_deg"),
               vilens_vs_ref_deg=med("vilens_k1_deg"), control_vs_ref_deg=med("control_k1_deg"))
    res["supported"] = bool(res["vilens_triangle_deg"] < 0.09 and res["control_triangle_deg"] >= 0.15)
    print({k: v for k, v in res.items() if k != "rows"})
    with open(out, "w") as fh:
        fh.write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
