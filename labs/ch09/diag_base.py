"""Chapter 9: is the LiDAR turned on the base? Sweeps taken at different headings have to agree.

    python -m labs.ch09.diag_base OUT_DIR [--smoke]

Section 9.2 finds 0.87 degrees about the vertical between the trajectory's rotations and the gyroscope's. The chain of
mountings between them starts with T_base_lidar. If that transform were turned by an angle d about the vertical, two
sweeps taken near each other at headings that differ by 60 degrees or more would disagree, and undoing d would bring
them together. For 60 such pairs and turns between -1.5 and 1.5 degrees: median distance of the returns of one sweep
from the planes of the other. The minimum is that of a parabola, its standard error from 500 resamples of the pairs.

Known answer, written before the run: with T_base_lidar turned by +0.4 degrees beforehand, the lowest point moves by
-0.4 degrees within two standard errors. Rule: the LiDAR's mounting can hold the 0.87 degrees only if 0.87 (or -0.87)
is within three standard errors of the lowest point. No survey is read. Writes diag_base.json.

History: two first runs with 20 pairs each, drawn differently, gave +0.09 (standard error 0.08) and -0.30 (0.12) degrees about
the vertical, further apart than their standard errors allow. The number of pairs was raised to 60 for that reason; the rule stayed.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from recon3d import spires as SP
from recon3d.deskew import gyro_poses, integrate, returns

ANG = np.array([-1.5, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 1.5])


def across(Q, P, k=8, reach=0.5):
    """Median distance (mm) of P from the local planes of Q."""
    d, nn = cKDTree(Q).query(P, k=k); n = d[:, -1] < reach; X = Q[nn[n]]; c = X.mean(1); X = X - c[:, None]
    l, v = np.linalg.eigh(np.einsum("nki,nkj->nij", X, X) / k); flat = (l[:, 0] < 0.02 ** 2) & (l[:, 1] > 4 * l[:, 0])
    return 1000 * np.median(np.abs(np.einsum("ni,ni->n", P[n] - c, v[:, :, 0])[flat]))


def main(out, smoke=False):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True); want = 4 if smoke else 60
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); S = SP.Sweeps("kb04"); tg, _, w = SP.imu("kb04"); turned = integrate(tg, w)
    mid = SP.interp(ts, T, S.t + 0.05); head = np.degrees(np.arctan2(mid[:, 1, 0], mid[:, 0, 0])); us = np.nonzero(np.isfinite(head))[0]; pairs = []
    for i in np.random.default_rng(2).permutation(us[us < len(S) - 60]):
        j = np.arange(i + 1, i + 50); dh = np.abs((head[j] - head[i] + 180) % 360 - 180); j = j[(dh > 60) & (np.linalg.norm(mid[j, :3, 3] - mid[i, :3, 3], axis=1) < 3)]
        if len(j) and len(pairs) < want:
            pairs.append((int(i), int(j[0])))
    data = []
    for pair in pairs:
        o = []
        for k in pair:
            p, t, _ = returns(S[k], farthest=20); o.append((p, gyro_poses(ts, T, turned, t)))
        data.append(o)

    def disagree(o, M):
        W = []
        for p, g in o:
            A = g @ M; x = np.einsum("nij,nj->ni", A[:, :3, :3], p) + A[:, :3, 3]; W.append(x[np.isfinite(x[:, 0])])
        return across(W[0], W[1][::4])

    turn = lambda ax, d: Rotation.from_euler(ax, d, degrees=True).as_matrix()
    lowest = lambda C: float((lambda p: -p[1] / 2 / p[0])(np.polyfit(ANG[1:-1], np.median(C, 0)[1:-1], 2)))
    res = dict(pairs=pairs, angles_deg=ANG.tolist())
    for ax, planted in (("z", 0.0), ("z", 0.4), ("x", 0.0), ("y", 0.0)):
        C = np.zeros((len(data), len(ANG)))
        for n, d in enumerate(ANG):
            M = SP.T_BASE_LIDAR.copy(); M[:3, :3] = turn(ax, d) @ turn(ax, planted) @ M[:3, :3]; C[:, n] = [disagree(o, M) for o in data]
        rng = np.random.default_rng(0); se = float(np.std([lowest(C[rng.integers(0, len(C), len(C))]) for _ in range(500)]))
        res[ax + ("_planted_0.4" if planted else "")] = dict(median_mm=np.median(C, 0).round(2).tolist(), lowest_deg=lowest(C), se_deg=se)
    moved = res["z_planted_0.4"]["lowest_deg"] - res["z"]["lowest_deg"]; res["planted_moves_by_deg"] = moved
    res["known_answer"] = bool(abs(moved + 0.4) <= 2 * res["z"]["se_deg"]); res["can_hold_0.87"] = bool(min(abs(res["z"]["lowest_deg"] - 0.87), abs(res["z"]["lowest_deg"] + 0.87)) <= 3 * res["z"]["se_deg"])
    (out / "diag_base.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
