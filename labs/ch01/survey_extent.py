"""Height extent of the survey, for the dense-grid example in Section 1.4.

Usage: python -m labs.ch01.survey_extent RUN_DIR
Writes RUN_DIR/survey_extent.json: the bounding box, the height band between the 1st and 99.9th
percentiles, and how many points lie more than 5 m outside that band.
"""
import json
import sys
from pathlib import Path

import numpy as np

from recon3d.pcd import read_pcd
from labs.ch01 import build_data as B


def main(run):
    p = B.xyz(read_pcd(B.S.tls_path(B.KEY)))
    z = p[:, 2]
    lo, hi = np.percentile(z, [1, 99.9])
    out = {
        "points": int(len(p)),
        "bbox_m": (p.max(0) - p.min(0)).tolist(),
        "band_1_to_99_9_m": float(hi - lo),
        "share_in_band": float(((z >= lo) & (z <= hi)).mean()),
        "points_more_than_5m_above_band": int((z > hi + 5).sum()),
        "points_more_than_5m_below_band": int((z < lo - 5).sum()),
        "z_min_max_m": [float(z.min()), float(z.max())],
    }
    Path(run, "survey_extent.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
