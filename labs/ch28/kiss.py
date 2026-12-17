"""Chapter 28: the published baseline, KISS-ICP 1.3.0 (Vizzo et al. 2023), on the same sweeps as odom.py.

    python -W error -m labs.ch28.kiss OUT_DIR [--smoke]

Same input as odom.py: raw sweeps from the first sweep the reference covers, identical dual-return copies removed,
ranges 1-60 m. KISS-ICP's own settings otherwise: its default voxel size of max_range / 100 = 0.6 m, at most 20 points
per voxel, adaptive threshold, de-skewing on. KISS-ICP de-skews to the end of each sweep (Preprocessing.cpp of
v1.3.0: pose exp((s - 1) omega) for the normalised time s), so its pose is scored at the sweep's last timestamp.
No check of its own: odom.py's O1 checks the scoring. Writes kiss-tum.txt and kiss.json beside odom.py's output.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from kiss_icp.config import KISSConfig
from kiss_icp.kiss_icp import KissICP

from labs.ch28 import odom as O
from recon3d import spires as SP
from recon3d.runrec import RunRecord


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True)
    ref = SP.tum(SP.seq_dir(O.KEY) / "processed/trajectory/gt-tum.txt"); sw = SP.Sweeps(O.KEY)
    ok = np.nonzero(np.isfinite(SP.interp(ref[0], ref[1], sw.t)[:, 0, 0]))[0]
    idx = list(range(ok[0], ok[0] + 600)) if smoke else list(range(ok[0], len(sw)))
    c = KISSConfig(); c.data.max_range = 60.0; c.data.min_range = 1.0; c.mapping.voxel_size = c.data.max_range / 100.0
    with RunRecord(out / "kiss", dict(smoke=smoke, config=c.model_dump(), first=int(idx[0]), n=len(idx)), []) as rec:
        k = KissICP(c); ts, Xs = [], []; t0 = time.time()
        for n, i in enumerate(idx):
            p, tau = O.sweep_points(sw[i])
            if len(p) < 1000:
                continue
            k.register_frame(p, tau); ts.append(float(tau.max())); Xs.append(k.last_pose.copy())
            if n % 1000 == 0:
                print("kiss", n, len(idx), flush=True)
        ts, Tb = np.array(ts), O.to_base(np.array(Xs))
        np.savetxt(out / "kiss-tum.txt", np.c_[ts, Tb[:, :3, 3], Rotation.from_matrix(Tb[:, :3, :3]).as_quat()], fmt="%.9f")
        res = dict(score=O.score(ts, Tb, ref), seconds=time.time() - t0, poses=len(ts))
        (out / "kiss.json").write_text(json.dumps(res, indent=1))
        print("kiss ATE", round(res["score"]["ate_m"], 3), {L: (round(d["mean_t_pct"], 2) if d["mean_t_pct"] is not None else None) for L, d in res["score"]["drift"].items()}, round(res["seconds"]))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
