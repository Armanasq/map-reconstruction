"""Thickness of the whole walk's map at the reference poses, with the sweeps straightened by the gyroscope.

    CH31_FIXED=1 python -W error -m labs.ch31.thickness_reference_full results/ch31/fix/thickness_reference_full.json [--smoke]

The 30.6 mm of Section 29.6 were measured with sweeps straightened by the reference trajectory, the whole-walk run of the
corrected refinement straightens them with the gyroscope. Written before the run: the prediction "below 30.6 mm" is judged
against 30.6 mm whatever comes out here. Known answers: the start and the refined poses of refine/full/gnc_fixed/poses.npz
give the thicknesses recorded in its refine.json to 0.05 mm. The reference has no poses at the start of the walk, so the
three are also measured on the poses that it has. --smoke: the 600 poses from the 1,000th on, without the known answers.
"""
import json, sys
from pathlib import Path

import numpy as np

from labs.ch31 import refine as RF
from recon3d import spires as SP

RUN = Path("results/ch31/refine/full/gnc_fixed")

if __name__ == "__main__":
    assert RF.GYRO, "set CH31_FIXED=1"
    record = json.loads((RUN / "refine.json").read_text()); z = np.load(RUN / "poses.npz")
    k = slice(1000, 1600) if "--smoke" in sys.argv else slice(None)
    t, start, refined = z["t"][k], z["start"][k], z["refined"][k]
    sw = SP.Sweeps(RF.KEY); RF._G["sw"] = sw; sid = np.searchsorted(sw.t, t, "right") - 1; RF._G["gyro"] = RF.gyroscope(t[0], t[-1])
    ref = SP.tum(SP.seq_dir(RF.KEY) / "processed/trajectory/gt-tum.txt"); truth = SP.interp(ref[0], ref[1], t) @ SP.T_BASE_LIDAR
    has = np.isfinite(truth).all((1, 2)); res = dict(poses=len(t), poses_with_reference=int(has.sum()))
    if "--smoke" not in sys.argv:
        for name, X, key in (("start_mm", start, "before"), ("refined_mm", refined, "after")):
            res[name] = RF.thickness(t, X, sid)["median_mm"]; print(name, res[name], flush=True)
            assert abs(res[name] - record[key]["thickness_mm"]) < 0.05, "known answer missed"
    for name, X in (("start_same_poses_mm", start), ("refined_same_poses_mm", refined), ("reference_mm", truth)):
        res[name] = RF.thickness(t[has], X[has], sid[has])["median_mm"]; print(name, res[name], flush=True)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
