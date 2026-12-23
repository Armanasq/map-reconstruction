"""Which rings see the rig: the returns nearer than 0.3 m, ring by ring (Chapter 11, Section 11.5).

    python -m labs.ch11.near_rings results/ch11/near_rings [--smoke]

Known answer, written before the run: over all 6,828 sweeps the ring counts add up to the 7,273,504 returns between 0.1
and 0.3 m that `survey/full/survey.json` counted (sum of its bins 2 to 5), exactly. A smoke run of 50 evenly spaced sweeps
must give the 50,151 of `survey/smoke/survey.json`. Writes near_rings.json.
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from recon3d.pcd import xyz
from recon3d.spires import Sweeps

EDGES = np.arange(0, 1.51, 0.05)                                              # the bins of the survey: 0.3 m is EDGES[6]


def part(idx):
    S = Sweeps("kb04"); n = np.zeros(64, np.int64)
    for i in idx:
        a = S[int(i)]; r = np.linalg.norm(xyz(a), axis=1); n += np.bincount(a["ring"][r < EDGES[6]], minlength=64)
    return n


def main(out, smoke):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); N = len(Sweeps("kb04"))
    idx = np.linspace(0, N - 1, 50).astype(int) if smoke else np.arange(N); w = int(os.environ.get("WORKERS", 4))
    with ProcessPoolExecutor(w) as ex:
        n = np.sum(list(ex.map(part, np.array_split(idx, 8 * w))), 0)
    known = sum(json.loads(Path(f"results/ch11/survey/{'smoke' if smoke else 'full'}/survey.json").read_text())["range_below_1_5m"]["counts"][:6])
    res = dict(sweeps=len(idx), nearer_than_m=0.3, returns=int(n.sum()), survey_counts=known, same_total=bool(n.sum() == known),
               by_ring=n.tolist(), share_of_the_lowest={str(k): float(n[:k].sum() / n.sum()) for k in (6, 10, 15)})
    (out / f"near_rings{'_smoke' if smoke else ''}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res)); return res["same_total"]


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1], "--smoke" in sys.argv) else 1)
