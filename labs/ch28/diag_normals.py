"""Chapter 28, diagnosis of the jumps: are the map's normals behind the error of a single registration?

diag_jumps_reg.py answered no, because a map of 100 points per voxel instead of 20 did not halve the error. But a plane comes from the
KNN nearest map points, so in a denser map the patch is smaller and its normal worse. Here the denser map also gets KNN 40, which keeps
the patch as large as before with five times the points. As before, map and guess are the reference's.

Rules, written before the first run (23 Dec):
  N0 known answer: on flat ground with noise s = 2 cm and cap points per m^2, a patch of k points has the radius sqrt(k / (pi cap)) and its
     normal a median error of 1.177 * 2 s sqrt(pi cap) / k. Measured within 25 % for (KNN, MAXPTS) = (8, 20), (8, 100), (40, 100)
  N1 the change works on real sweeps: in the jump window (40, 100) has a patch radius within 0.8 to 1.25 of that of (8, 20), and an
     expected error of the normals, from the scatter of each patch about its plane, of at most 0.6 of it. If not, the test says nothing
  Verdict, on the median rotation error in the jump window, (40, 100) over (8, 20): at most 0.5: the normals are the main cause; at least
     0.75: they are not; between: undecided. Prediction: at least 0.75
Run: python -W error -m labs.ch28.diag_normals OUT.json [--smoke]      (12 to 25 minutes, under 2 GB; --smoke: 10 sweeps per window).
OUT.json is written after every case, and a run that was stopped goes on from there."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

import labs.ch28.odom as OD
from recon3d import spires as SP

CASES = ((8, 20), (8, 100), (40, 100))


def patches(M, q):
    """For the points q with a plane, as OD.register finds them: radius of the patch (m), expected error of the normal (deg), normal."""
    d, j = M.tree.query(q, k=OD.KNN, distance_upper_bound=OD.MAXD); ok = np.isfinite(d).all(1); X = M.pts[j[ok]]
    X = X - X.mean(1, keepdims=True); size, V = np.linalg.eigh(np.einsum("nki,nkj->nij", X, X)); flat = size[:, 0] < 0.1 * size[:, 1]
    size = np.maximum(size[flat], 1e-12); s2 = size[:, 0] / (OD.KNN - 3)                      # variance about the plane, three numbers fitted
    return d[ok][flat, -1], np.degrees(np.sqrt(s2 / size[:, 1] + s2 / size[:, 2])), V[flat][:, :, 0]


def by_hand():
    g, rows = np.random.default_rng(0), []
    ground = lambda n, half: np.c_[g.uniform(-half, half, (n, 2)), g.normal(0.5, 0.02, n)]
    for OD.KNN, OD.MAXPTS in CASES:
        M = OD.Map(); M.add(ground(100_000, 8), np.zeros(3)); N = patches(M, ground(3000, 6))[2]
        rows.append((float(np.degrees(np.median(np.arccos(np.minimum(np.abs(N[:, 2]), 1))))), float(np.degrees(1.177 * 0.04 * np.sqrt(np.pi * OD.MAXPTS) / OD.KNN))))
    return rows


def window(sweeps, ref, first, stop, warm=30):
    M, rows, radius, tilt = OD.Map(), [], [], []
    for i in range(first - warm, stop):
        p, tau = OD.sweep_points(sweeps[i]); G = SP.interp(*ref, np.r_[np.median(tau), tau]) @ SP.T_BASE_LIDAR
        assert np.isfinite(G).all(), i
        rel = np.linalg.inv(G[0]) @ G[1:]; src = OD.voxel_down(np.einsum("nij,nj->ni", rel[:, :3, :3], p) + rel[:, :3, 3], OD.VOX_S)
        world = src @ G[0][:3, :3].T + G[0][:3, 3]
        if i >= first:
            E = np.linalg.inv(G[0]) @ OD.register(src, M, G[0])[0]; a, b, _ = patches(M, world); radius.append(np.median(a)); tilt.append(np.median(b))
            rows.append((np.degrees(Rotation.from_matrix(E[:3, :3]).magnitude()), 100 * np.linalg.norm(E[:3, 3]), len(a) / len(src)))
        M.add(world, G[0][:3, 3])
    r = np.array(rows)
    return dict(turn_deg=np.median(r[:, 0]), turn_deg_p90=np.percentile(r[:, 0], 90), shift_cm=np.median(r[:, 1]), with_plane=np.median(r[:, 2]),
                patch_m=np.median(radius), normal_deg=np.median(tilt), n=len(r))


if __name__ == "__main__":
    count = 10 if "--smoke" in sys.argv else 125; path = Path(sys.argv[1]); hand = by_hand(); print("normal error on flat ground, measured and by hand (deg):", np.round(hand, 2).tolist())
    out = {"flat_ground_deg": hand, "N0": all(abs(a / b - 1) < 0.25 for a, b in hand), **(json.loads(path.read_text()) if path.exists() else {})}
    ref, sweeps = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"), SP.Sweeps("kb04")
    for name, first in (("jump", 2650), ("early", 1000)):
        for OD.KNN, OD.MAXPTS in CASES:
            key = f"{name} k{OD.KNN} cap{OD.MAXPTS}"
            if key in out: continue
            r = out[key] = {k: round(float(v), 4) for k, v in window(sweeps, ref, first, first + count).items()}
            path.write_text(json.dumps(out, indent=1)); print(key, r, flush=True)
    a, b = out["jump k8 cap20"], out["jump k40 cap100"]; q = b["turn_deg"] / a["turn_deg"]
    out["N1"] = bool(0.8 <= b["patch_m"] / a["patch_m"] <= 1.25 and b["normal_deg"] <= 0.6 * a["normal_deg"]); out["ratio"] = round(q, 3)
    out["verdict"] = "says nothing" if not (out["N0"] and out["N1"]) else "main cause" if q <= 0.5 else "not the main cause" if q >= 0.75 else "undecided"
    path.write_text(json.dumps(out, indent=1))
    print({k: out[k] for k in ("N0", "N1", "ratio", "verdict")})
