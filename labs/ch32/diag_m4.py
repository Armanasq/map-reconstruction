"""Cause test for the smoke failure of M4 (Chapter 32), written before running.

Observation: PnP of cam0 at t + 1.0 s against points triangulated from the pair (t, t + 0.5 s) lands a median 8.1 cm
and 0.57 deg from the reference over the 3 smoke pairs (one of the three failed outright); M4 asks for 0.5 deg.
Hypothesis H1: the error comes from the 3D points, not from PnP. The triangulated points carry a median depth error
of 3.3 % (M3), and with points at 5-10 m a lateral position error of a few cm trades against a rotation of
several tenths of a degree, so both errors follow from the points.
Test: on 10 pairs spread over the walk, run the same PnP (same matches, same bearings, same RANSAC) twice: with the
triangulated points, and with each point replaced by the LiDAR return projected within 1.5 px of the same pixel in
the first image (the instrument of M3, accurate to about 2 cm). Rule: H1 is supported if, over the pairs where both
run, the median rotation error with LiDAR points is below 0.2 deg and the median position error below 3 cm, while
with triangulated points the rotation median exceeds 0.4 deg. Refuted otherwise.
History: the first two attempts crashed inside our PnP (an empty refit, then a singular Gauss-Newton matrix), and in
the two pairs completed before the second crash our PnP failed outright on 3 of 4 runs, with either set of points.
That raised a second hypothesis, added (with its rule) before the third attempt:
H2: our PnP (a 6-point DLT inside RANSAC with a 2 px threshold) is the cause. COLMAP's P3P in LO-RANSAC with
non-linear refinement (pycolmap, seeded, its default 12 px threshold) on the same correspondences with triangulated
points gives a median rotation error below 0.2 deg and a median position error below 3 cm over the pairs where it
runs, while ours exceeds 0.4 deg. Our failures count as infinite errors in every median of this test.
Result of the third attempt (5 pairs with enough points; diag_m4_h1h2.json): both refuted by their rules. Ours with
triangulated points: median 0.27 deg and 5.7 cm, 2 of 5 failed; ours with LiDAR points: 3 of 5 failed; COLMAP with
triangulated points 0.18 deg and 1.5 cm, with LiDAR points 0.10 deg and 1.3 cm, no failure. The smoke's 0.57 deg did
not recur on these pairs; the failures of our PnP did.
H3 (added before the fourth attempt): our 2 px threshold causes the failures. At 7 m, the 1.5 cm and 0.2 deg that
COLMAP leaves already put the reference projections 2-4 px from the features, so a 2 px consensus finds few points.
Rule: our PnP with COLMAP's 12 px threshold, otherwise unchanged, on the same correspondences with triangulated
points, fails on no pair and its median rotation error is below 0.3 deg. Supported if both hold.
    python -W error -m labs.ch32.diag_m4 OUT.json
"""
import json, sys
import numpy as np
from scipy.spatial import cKDTree
from labs.ch32 import mvg as M


def main(out):
    img = M.Images(); rng = np.random.default_rng(3204); rows = []
    for t in np.linspace(img.t[0][0] + 20, img.t[0][-1] - 5, 10):
        i1, i2, i3 = img.nearest(0, t), img.nearest(0, t + M.GAP), img.nearest(0, t + M.PNP_GAP)
        W1, W2, W3 = (M.cam_pose(0, img.t[0][i]) for i in (i1, i2, i3))
        if not all(np.isfinite(W).all() for W in (W1, W2, W3)):
            continue
        k1, d1 = M.features(img.gray(0, i1)); k2, d2 = M.features(img.gray(0, i2)); m = M.match(d1, d2)
        b1, b2 = M.CAMS[0].unproject(k1[m[:, 0]]), M.CAMS[0].unproject(k2[m[:, 1]])
        E, inl, _ = M.ransac_E(b1, b2, rng)
        C1, C2 = np.linalg.inv(W1), np.linalg.inv(W2); X = M.triangulate(C1, C2, b1[inl], b2[inl])
        r1, r2 = X - W1[:3, 3], X - W2[:3, 3]
        ang = np.degrees(np.arccos(np.clip(np.sum(r1 * r2, 1) / np.linalg.norm(r1, axis=1) / np.linalg.norm(r2, axis=1), -1, 1)))
        front = np.sum((X @ C1[:3, :3].T + C1[:3, 3]) * b1[inl], 1) > 0
        uvL, dL = M.lidar_in_camera(0, img.t[0][i1], W1); dist, j = cKDTree(uvL).query(k1[m[inl, 0]], k=1)
        good = front & (ang > 2) & (dist < 1.5)                         # points that have a LiDAR depth too
        if good.sum() < 12:
            rows.append(dict(t=float(t - img.t[0][0]), points=int(good.sum()), skipped="fewer than 12 points with LiDAR depth")); continue
        XL = W1[:3, 3] + (b1[inl][good] @ W1[:3, :3].T) * dL[j[good]][:, None]   # LiDAR point along the same ray
        k3, d3 = M.features(img.gray(0, i3)); m3 = M.match(d1[m[inl, 0]][good], d3)
        row = dict(t=float(t - img.t[0][0]), points=int(good.sum()), matches=int(len(m3)), median_depth=float(np.median(dL[j[good]])))
        if len(m3) >= 12:
            b3 = M.CAMS[0].unproject(k3[m3[:, 1]])
            uv3 = k3[m3[:, 1]]
            for name, P in (("tri", X[good][m3[:, 0]]), ("lidar", XL[m3[:, 0]])):
                for impl in ("ours", "colmap", "ours12"):
                    if impl == "ours12" and name != "tri":
                        continue
                    if impl == "ours12":
                        T, inl3 = M.ransac_pnp(P, b3, np.random.default_rng(3205), thr=12 / 698)
                    elif impl == "ours":
                        T, inl3 = M.ransac_pnp(P, b3, np.random.default_rng(3205))
                    else:
                        r = M.pnp_colmap(uv3, P, M.CAMS[0]); T, inl3 = (None, None) if r is None else (np.vstack([r[0], [0, 0, 0, 1]]), r[1])
                    key = name if impl == "ours" else name + "_" + impl
                    if T is None:
                        row[key] = dict(pos=float("inf"), rot=float("inf"), inliers=0); continue
                    Wc = np.linalg.inv(T)
                    row[key] = dict(pos=float(np.linalg.norm(Wc[:3, 3] - W3[:3, 3])), rot=M.rot_err(Wc[:3, :3], W3[:3, :3]), inliers=int(np.sum(inl3)))
        rows.append(row); print(row, flush=True)
    both = [r for r in rows if "tri" in r]
    res = dict(rows=rows, pairs=len(both))
    for k in ("tri", "lidar", "tri_colmap", "lidar_colmap", "tri_ours12"):
        res[k + "_rot_median"] = float(np.median([r[k]["rot"] for r in both])); res[k + "_pos_median"] = float(np.median([r[k]["pos"] for r in both]))
        res[k + "_failures"] = int(sum(np.isinf(r[k]["rot"]) for r in both))
    res["H1_supported"] = bool(res["lidar_rot_median"] < 0.2 and res["lidar_pos_median"] < 0.03 and res["tri_rot_median"] > 0.4)
    res["H3_supported"] = bool(res["tri_ours12_failures"] == 0 and res["tri_ours12_rot_median"] < 0.3)
    res["H2_supported"] = bool(res["tri_colmap_rot_median"] < 0.2 and res["tri_colmap_pos_median"] < 0.03 and res["tri_rot_median"] > 0.4)
    json.dump(res, open(out, "w"), indent=1); print({k: v for k, v in res.items() if k != "rows"})


if __name__ == "__main__":
    main(sys.argv[1])
