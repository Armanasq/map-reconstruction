"""Diagnostic for Chapter 11: where are the returns nearer than 0.35 m?

    python -m labs.ch11.diag_near OUT_DIR

If they are the rig or its operator, they come from the same rings and azimuths in nearly every sweep. For 200
sweeps spread over the sequence: per (ring, 3 deg sector), the share of sweeps with a return nearer than 0.35 m, and
how many of all near returns fall in cells present in at least 90 % of sweeps. Writes diag_near.json.
"""
import json, sys
from pathlib import Path
import numpy as np
from recon3d.pcd import xyz
from recon3d.spires import Sweeps


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); S = Sweeps("kb04"); idx = np.linspace(0, len(S) - 1, 200).astype(int)
    seen = np.zeros((64, 120)); cnt = np.zeros((64, 120)); elev = []
    for i in idx:
        a = S[int(i)]; p = xyz(a); r = np.linalg.norm(p, axis=1); m = r < 0.35
        ring = a["ring"][m].astype(int); sec = (np.degrees(np.arctan2(p[m, 1], p[m, 0])) % 360 // 3).astype(int)
        c = np.zeros((64, 120)); np.add.at(c, (ring, sec), 1); cnt += c; seen += c > 0
        elev.append(np.degrees(np.arcsin(p[m, 2] / r[m])))
    share = seen / len(idx); fixed = share >= 0.9
    el = np.concatenate(elev); rings = np.nonzero(fixed.any(1))[0]; secs = np.nonzero(fixed.any(0))[0]
    res = dict(sweeps=len(idx), cells_with_near=int((seen > 0).sum()), cells_in_90pct=int(fixed.sum()),
               near_returns_in_90pct_cells=float(cnt[fixed].sum() / cnt.sum()), rings_of_fixed=rings.tolist(),
               azimuth_deg_of_fixed=[int(secs.min() * 3), int(secs.max() * 3 + 3)] if len(secs) else None,
               elevation_deg_p5_p50_p95=np.percentile(el, [5, 50, 95]).tolist())
    (out / "diag_near.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
