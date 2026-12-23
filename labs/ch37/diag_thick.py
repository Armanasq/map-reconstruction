"""Does the thickness of a surface in the map make the corrected rule of visibility remove what is in view?

    python -W error -m labs.ch37.diag_thick OUT_DIR

Made-up ground 1.5 m below a level camera 1, one point per 5 cm voxel, 3 m to `reach` ahead, its height spread by a normal error. Nothing hides anything.
Known answer: without the error the corrected rule keeps at least 99 % (A3 of diag_cell.py). The shares with an error are measured, without a criterion.
A first run in a scratch script showed the numbers before this program was written. The effect on the real map is measured in diag_surface.py.
"""
import json, sys
from pathlib import Path

import numpy as np

from labs.ch37 import colour as CO
from recon3d.runrec import RunRecord


def ground(reach, sigma):
    g = np.random.default_rng(37); n = int(4608 * reach); p = np.c_[g.uniform(-3, 3, n), g.uniform(3, reach, n)]
    p = p[np.unique(np.floor(p / CO.VOX), axis=0, return_index=True)[1]]; return np.c_[p[:, 0], 1.5 + sigma * g.standard_normal(len(p)), p[:, 1]]


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); cam = CO.cameras()[1]; rows = []
    with RunRecord(out, dict(voxel=CO.VOX), []):
        for reach in (8, 14, 28):
            for sigma in (0, 0.005, 0.01, 0.02, 0.03):
                G = ground(reach, sigma); n = len(CO.visible(cam, G, False)[0]); rows.append(dict(reach_m=reach, sigma_m=sigma, points=n, corrected=len(CO.visible(cam, G, True, CO.VOX)[0]) / n, cells=len(CO.visible(cam, G, True)[0]) / n)); print(rows[-1], flush=True)
        ok = all(r["corrected"] >= 0.99 for r in rows if r["sigma_m"] == 0); print("known answer", ok); (out / "diag_thick.json").write_text(json.dumps(dict(known=dict(PASS=ok), rows=rows), indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
