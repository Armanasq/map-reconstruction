"""Second cause test for PnP at 2 px: on the hands-on pair (cam0 at t0 + 20 s, + 0.5 s, third image + 1.0 s), our
2 px RANSAC PnP failed although 64 points agreed with its best sample.

    python -W error -m labs.ch32.diag_pnp2 OUT_JSON

Rule, written after a first exploratory run of the same computation and before this script ran (so it confirms
the exploratory numbers, it did not predict them): if the reference pose of the third image puts many more points within 2 px
than the best of the 500 six-point linear solutions does, and that best solution lies far from the reference, then
the failure comes from the minimal linear solver (six points with centimetre errors rarely give a pose close enough
for the true inliers to fall within 2 px), not from a lack of points that fit the true pose within 2 px.

Result (runs/ch32/diag_pnp2.json): the reference pose has 389 of 728 points within 2 px (median residual 1.9 px) and
717 within 12 px; the best six-point sample had 64, from a pose 14.0 m and 13.3 deg from the reference, and the
Gauss-Newton refinement from its 64 points was degenerate. Supported.
"""
import json, sys
from pathlib import Path
import numpy as np
from labs.ch32 import mvg as M
from labs.ch32 import geom as G


def main(out):
    cam = M.CAMS[0]; img = M.Images(); t = img.t[0][0] + 20
    i1, i2, i3 = img.nearest(0, t), img.nearest(0, t + 0.5), img.nearest(0, t + 1.0)
    k1, d1 = M.features(img.gray(0, i1)); k2, d2 = M.features(img.gray(0, i2)); m = G.match(d1, d2)
    W1, W2, W3 = (M.cam_pose(0, img.t[0][i]) for i in (i1, i2, i3))
    b1, b2 = cam.unproject(k1[m[:, 0]]), cam.unproject(k2[m[:, 1]])
    E, inl, _ = G.ransac_E(b1, b2, np.random.default_rng(32))
    C1, C2 = np.linalg.inv(W1), np.linalg.inv(W2); Xw = G.triangulate(C1, C2, b1[inl], b2[inl])
    r1, r2 = Xw - W1[:3, 3], Xw - W2[:3, 3]
    ang = np.degrees(np.arccos(np.sum(r1 * r2, 1) / np.linalg.norm(r1, axis=1) / np.linalg.norm(r2, axis=1)))
    front = np.sum((Xw @ C1[:3, :3].T + C1[:3, 3]) * b1[inl], 1) > 0; good = front & (ang > 2)
    k3, d3 = M.features(img.gray(0, i3)); m3 = G.match(d1[m[inl, 0]][good], d3)
    X, b3 = Xw[good][m3[:, 0]], cam.unproject(k3[m3[:, 1]])
    rng = np.random.default_rng(3205); best = None
    for _ in range(500):
        s = rng.choice(len(X), 6, replace=False); T = G.pnp_dlt(X[s], b3[s]); il = G.ang_res(T, X, b3) < 2 / 698
        if best is None or il.sum() > best.sum():
            best = il
    T0 = G.pnp_dlt(X[best], b3[best]); Wc = np.linalg.inv(T0); rr = G.ang_res(np.linalg.inv(W3), X, b3) * 698
    r = dict(points=int(len(X)), best_sample_inliers=int(best.sum()), best_pose_pos_m=float(np.linalg.norm(Wc[:3, 3] - W3[:3, 3])),
             best_pose_rot_deg=G.rot_err(Wc[:3, :3], W3[:3, :3]), refine_degenerate=G.pnp_refine(T0, X[best], b3[best]) is None,
             reference_within_2px=int((rr < 2).sum()), reference_within_12px=int((rr < 12).sum()), reference_median_px=float(np.median(rr)))
    r["supported"] = bool(r["reference_within_2px"] > 3 * r["best_sample_inliers"] and r["best_pose_pos_m"] > 1.0)
    print(r); Path(out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
