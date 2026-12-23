"""Thickness of the 60 s map at the reference poses, with the sweeps straightened by the gyroscope.

    CH31_FIXED=1 python -W error -m labs.ch31.thickness_reference results/ch31/fix/thickness_reference.json

Section 31.5 compares the corrected refinement (39.7 to 19.8 mm) with the reference poses, and the 36.9 mm of the first
version were measured with a uniform motion inside each sweep. Known answers, written before the run: the injected and
the refined poses of fix/refine_inject_poses.npz give the thicknesses recorded in fix/refine_inject.json to 0.05 mm.
"""
import json, sys
from pathlib import Path

import numpy as np

from labs.ch31 import refine as RF
from recon3d import spires as SP

if __name__ == "__main__":
    assert RF.GYRO, "set CH31_FIXED=1"
    record = json.loads(Path("results/ch31/fix/refine_inject.json").read_text())
    z = np.load("results/ch31/fix/refine_inject_poses.npz"); t = z["t"]
    sw = SP.Sweeps(RF.KEY); RF._G["sw"] = sw; sid = np.searchsorted(sw.t, t, "right") - 1; RF._G["gyro"] = RF.gyroscope(t[0], t[-1])
    h = {k: RF.thickness(t, z[k], sid)["median_mm"] for k in ("start", "refined", "truth")}
    ok = all(abs(h[a] - record[b]["thickness_mm"]) < 0.05 for a, b in (("start", "before"), ("refined", "after")))
    res = dict(injected_mm=h["start"], refined_mm=h["refined"], reference_mm=h["truth"], known_answers=ok)
    print(json.dumps(res)); Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
