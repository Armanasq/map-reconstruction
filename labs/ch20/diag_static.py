"""Chapter 20: cause test for the flat curve of condition 1 on the smoke run (median 15.88 mm at k = 8, 4, 2, 1).

    python -W error -m labs.ch20.diag_static RUNS_DIR [--smoke]

Fuses the largest square of the region under condition 1 at k = 8 and k = 1 and reports, per vertex, the update count
W of its voxel and its distance to the survey. If more sweeps help per voxel, the median error falls with W within
each run. It also measures how far the snapped returns themselves lie from the survey. The run also repeats condition 1 without noise: the error left then is the floor that snapping to the
survey and meshing leave, whatever the number of observations.
Result (16 Dec, smoke): with and without noise the median error was 15.8 and 15.7 mm at k = 8, 14.9 mm at k = 1, and
the snapped returns lay 17.3 mm from the survey (real returns 24.5 mm): the simulation, not the noise, set the error.
"""
import json, sys
from pathlib import Path
import numpy as np
import labs.ch15.accumulate as A
import labs.ch16.surfaces as M
import labs.ch20.obs as O


def main(runs, smoke):
    tag = "smoke" if smoke else "full"; root = Path(runs) / "ch20/obs"; out = root / tag
    ref18 = json.loads((Path(runs) / f"ch18/fusion/{tag}/fusion.json").read_text()); A.init(); M.init(out)
    sqs, cnt, *_ = O.prepare(root, out, smoke, np.random.default_rng(2000), ref18); q0 = max(sqs, key=lambda q: cnt.get(q, 0))
    O.G["diag"] = True; res = {}
    rows = np.nonzero(O.in_square(q0) & O.G["dedup"])[0]; Pq = O.G["P"][rows]; Oq = O.G["O"][O.G["g"][rows]]
    Q = O.snapped(Pq, Oq); ok = np.isfinite(Q[:, 0]); dq = 1e3 * O.G["tree"].query(Q[ok], workers=4)[0]
    u = (Pq[ok] - Oq[ok]) / np.linalg.norm(Pq[ok] - Oq[ok], axis=1)[:, None]
    res["snapped"] = dict(returns=int(len(rows)), kept=int(ok.sum()), median_to_survey_mm=float(np.median(dq)),
                          p90_mm=float(np.percentile(dq, 90)), real_median_mm=float(np.median(1e3 * O.G["tree"].query(Pq, workers=4)[0])))
    for noise in (True, False):
        if not noise:
            O.G["noise"] = np.zeros_like(O.G["noise"])
        for k in (8, 1):
            r = O.job((("static", "mean", k, 0), q0, False)); w, e = r["vW"], r["ve"]; ok = np.isfinite(w)
            bins = [1, 2, 4, 8, 16, 32, 64, 1e9]; per = {}
            for a, b in zip(bins[:-1], bins[1:]):
                m = ok & (w >= a) & (w < b)
                if m.sum() >= 50:
                    per[f"{a}-{b:g}"] = dict(vertices=int(m.sum()), median_mm=float(np.median(e[m])))
            res[f"{'noise' if noise else 'no_noise'}_k{k}"] = dict(vertices=int(len(e)), median_mm=float(np.median(e)),
                                                                    p25_mm=float(np.percentile(e, 25)), median_W=float(np.nanmedian(w)), by_W=per)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
