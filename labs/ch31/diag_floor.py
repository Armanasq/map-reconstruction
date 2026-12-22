"""Chapter 31: how close to the pose at the middle of a sweep can any rigid registration come?

    python -W error -m labs.ch31.diag_floor OUT_JSON

No map and no registration here. For each sweep of the stretch the true world position of every return is known (the reference trajectory at
the return's own time, as in diag_f1e.py). The sweep is de-skewed as refine.py does and the rigid pose that fits the true positions best in
the least-squares sense is computed (Kabsch). Its distance from the pose at the middle of the sweep is a floor for F1: a perfect map and
perfect matches still give that. The same with the reference smoothed (Gaussian, 0.1 s) shows how much of the floor is its jitter.

Rule, written before running: the floor explains what is left of F1's error (1.66 cm from the true start with the settings of 22 Dec) if it is at least
two thirds of it (1.1 cm); it does not if it is below 0.5 cm.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from labs.ch28 import odom as O
from labs.ch31 import refine as RF
from recon3d import spires as SP
from recon3d.register import kabsch, transform


def floor(ref, tb, sid, sw, central):
    X = SP.interp(*ref, tb) @ SP.T_BASE_LIDAR; e = []
    for i in range(1, len(tb) - 1, 3):
        p, tau = O.sweep_points(sw[int(sid[i])]); p, tau = p[::20], tau[::20]; G = SP.interp(*ref, tau) @ SP.T_BASE_LIDAR; w = np.einsum("nij,nj->ni", G[:, :3, :3], p) + G[:, :3, 3]
        lo, hi = (i - 1, i + 1) if central else (i - 1, i); xi = O.log6(np.linalg.inv(X[lo]) @ X[hi]) / (tb[hi] - tb[lo]); q = O.deskew(p, tau, tb[i], xi)
        T = kabsch(q, w); e.append(RF.RG.err(X[i], T) + (float(np.median(np.linalg.norm(transform(T, q) - w, axis=1))),))
    return dict(zip(("position_m", "angle_deg", "point_residual_m"), np.median(np.array(e), 0).tolist()))


def main(out):
    t, T = SP.tum(SP.seq_dir(RF.KEY) / "processed/trajectory/gt-tum.txt"); sw = SP.Sweeps(RF.KEY); res = {}
    ok = np.nonzero(np.isfinite(SP.interp(t, T, sw.t + 0.1)[:, 0, 0]) & np.isfinite(SP.interp(t, T, sw.t)[:, 0, 0]))[0]; tb = sw.t[ok] + 0.05; k = (tb >= tb[0] + 300) & (tb < tb[0] + 360); tb = tb[k]; sid = ok[k]
    fin = np.isfinite(T[:, 0, 0]); S = T.copy(); dt = float(np.median(np.diff(t[fin]))); S[fin, :3, 3] = gaussian_filter1d(T[fin, :3, 3], 0.1 / dt, axis=0)
    from scipy.spatial.transform import Rotation
    M = gaussian_filter1d(T[fin, :3, :3].reshape(-1, 9), 0.1 / dt, axis=0).reshape(-1, 3, 3); U, _, Vt = np.linalg.svd(M); S[fin, :3, :3] = U @ Vt
    j = np.linalg.norm(T[fin, :3, 3] - S[fin, :3, 3], axis=1); res["reference_rate_hz"] = 1 / dt; res["jitter_median_m"] = float(np.median(j)); res["jitter_median_deg"] = float(np.degrees(np.median(Rotation.from_matrix(np.einsum("nji,njk->nik", S[fin, :3, :3], T[fin, :3, :3])).magnitude())))
    for name, R in (("reference", T), ("reference smoothed", S)):
        for c in (False, True):
            res[f"{name}, {'both neighbours' if c else 'previous pose'}"] = floor((t, R), tb, sid, sw, c)
    f = res["reference, both neighbours"]["position_m"]; res["verdict"] = "explains it" if f >= 0.011 else "does not" if f < 0.005 else "partly"
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
