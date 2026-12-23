"""Chapter 31.5: what kind of error the corrected refinement leaves on the real sweeps.

    python -W error -m labs.ch31.left_over OUT_JSON

Reads the 602 poses with known errors before and after the first and the corrected refinement. For each: the median distance from the reference, the same
after one rigid motion common to all poses, and the correlation of what is then left between sweeps 0.1 and 1 s apart (mean over the three axes).
Known answers: the medians without the common motion equal those in the two records, and the injected errors have a correlation of 0 within 3 / sqrt(602).
"""
import json, sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parents[2] / "results/ch31"


def off(X, Y):
    E = np.linalg.inv(Y) @ X; return float(np.median(np.linalg.norm(E[:, :3, 3], axis=1))), float(np.degrees(np.median(Rotation.from_matrix(E[:, :3, :3]).magnitude())))


def common(X, Y):
    """X moved by the one rigid motion that brings it closest to Y."""
    D = Y @ np.linalg.inv(X); C = np.eye(4); C[:3, :3] = Rotation.from_matrix(D[:, :3, :3]).mean().as_matrix(); C[:3, 3] = (Y[:, :3, 3] - X[:, :3, 3] @ C[:3, :3].T).mean(0); return C @ X


def main(out):
    res = {}
    for name, poses, record in (("first", "refine/smoke/poses.npz", "refine/smoke/refine.json"), ("corrected", "fix/refine_inject_poses.npz", "fix/refine_inject.json")):
        z = np.load(HERE / poses); f = json.loads((HERE / record).read_text())["F1"]
        for k in ("start", "refined"):
            m = common(z[k], z["truth"]); e = m[:, :3, 3] - z["truth"][:, :3, 3]; e = e - e.mean(0); c = lambda n: float(np.mean([np.corrcoef(e[:-n, a], e[n:, a])[0, 1] for a in range(3)]))
            raw, rest = off(z[k], z["truth"]), off(m, z["truth"]); known = f["injected_median_m" if k == "start" else "refined_median_m"]
            res[f"{name}|{k}"] = dict(median_m=raw[0], median_deg=raw[1], after_common_motion_m=rest[0], after_common_motion_deg=rest[1], correlation_0_1_s=c(1), correlation_1_s=c(10), known_answer=bool(abs(raw[0] - known) < 1e-6 and (k == "refined" or abs(c(1)) < 3 / np.sqrt(len(e)))))
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
