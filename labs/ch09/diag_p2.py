"""Diagnostic for the Chapter 9 failure of P2: do the rotation minima depend on range?

    python -m labs.ch09.diag_p2 OUT_DIR

A rotation error of the calibration, or a bias of the LiDAR's own beam angles, moves a return by the same angle at
any range. A translation error t moves it by about t / r. The full run's images (120 per camera) are scored again
with the edge returns split at 6 m, and the rotation scans repeated per band; 200 bootstrap resamples give the
minima's 95 % intervals. Writes diag_p2.json.

With --colmap the intrinsics come from COLMAP's self-calibration (as in Chapter 7) instead of Kalibr's, and the
output goes to diag_p2_colmap.json: if the minima move, the intrinsics and the rotation scan are confounded.
"""
import io, json, sys, zipfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from recon3d.camera import Fisheye
from recon3d.spires import ROOT, Sweeps, T_BASE_LIDAR, T_CAM_LIDAR, interp, seq_dir, tum
from labs.ch07.lines import colmap_cams
from labs.ch09.project import ANG, distance_map, score, world_returns

SPLIT = 6.0


def main(out, colmap=False):
    from PIL import Image
    out = Path(out); out.mkdir(parents=True, exist_ok=True); seq = seq_dir("kb04"); ts, T = tum(seq / "processed/trajectory/gt-tum.txt")
    z = zipfile.ZipFile(seq / "raw/images.zip"); names = sorted(n for n in z.namelist() if n.endswith(".jpg")); S = Sweeps("kb04")
    rng = np.random.default_rng(9); res = dict(split_m=SPLIT)
    for c in range(3):
        cam = colmap_cams(seq / "processed/colmap/transforms_colmap.json")[c] if colmap else Fisheye.from_yaml(ROOT / f"calibration/cam{c}.yaml"); T_cl = T_CAM_LIDAR[c] @ np.linalg.inv(T_BASE_LIDAR)
        mine = [n for n in names if n.startswith(f"cam{c}/")]; tim = np.array([float(Path(n).stem) for n in mine])
        mine = [n for n, t in zip(mine, tim) if ts[0] + 1 < t < ts[-1] - 1]; pick = [mine[i] for i in np.linspace(0, len(mine) - 1, 120).astype(int)]
        cur = {b: {a: [] for a in "xyz"} for b in ("near", "far")}; npts = {"near": [], "far": []}
        for n in pick:
            ti = float(Path(n).stem); Tc = T_cl @ np.linalg.inv(interp(ts, T, [ti])[0])
            pw, rr = world_returns(S, ts, T, ti); Pc = pw @ Tc[:3, :3].T + Tc[:3, 3]; f = Pc[:, 2] > 0.2; Pc, rr = Pc[f], rr[f]
            D = distance_map(np.asarray(Image.open(io.BytesIO(z.read(n))).convert("L"), dtype=np.float64) / 255)
            for b, m in (("near", rr < SPLIT), ("far", rr >= SPLIT)):
                npts[b].append(int(m.sum()))
                for ax, a in enumerate("xyz"):
                    cur[b][a].append([score(D, cam.project(Pc[m] @ Rotation.from_rotvec(np.radians(d) * np.eye(3)[ax]).as_matrix().T)) for d in ANG])
        r = {}
        for b in cur:
            r[b] = dict(edge_returns_median=float(np.median(npts[b])))
            for a in "xyz":
                C = np.array(cur[b][a]); C = C[np.isfinite(C).all(1)]; m = len(C); bc = C[rng.integers(0, m, (200, m))].mean(1)
                amin = ANG[np.argmin(bc, 1)]
                r[b][a] = dict(best=float(ANG[np.argmin(C.mean(0))]), ci95=[float(np.percentile(amin, 2.5)), float(np.percentile(amin, 97.5))], images=m)
        res[f"cam{c}"] = r
    res["intrinsics"] = "colmap" if colmap else "kalibr"
    (out / ("diag_p2_colmap.json" if colmap else "diag_p2.json")).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--colmap" in sys.argv)
