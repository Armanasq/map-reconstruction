"""Was a turn poorly held before the odometry of Chapter 28 failed at 267 s? The page judged the geometry by the translation block,
which cannot see a free turn (Section 27.3). Here the whole scaled problem is judged, `least` of recon3d.register.observability.

Rule, written before the first run (23 Dec):
  supported  (geometry good, turns included): the median of `least` over the sweeps from 255.5 to 266 s is at least half its median
             on a good stretch (104.5 to 114 s), and no sweep before 266 s is below 0.01, the limit of Chapter 27
  refuted    a sweep before 266 s is below 0.01
  undecided  otherwise
Known answer: `weakest`, the old measure, is about 0.27 before the failure and drops at it, as on the page.
Run: python -W error -m labs.ch28.diag_least OUT.json      (3 minutes, under 2 GB)"""
import json, sys
import numpy as np
import recon3d.odometry as odometry, recon3d.spires as SP
from recon3d.register import observability, transform

seen = []; register = odometry.register_to_map


def watched(source, world, guess, **options):
    fit = register(source, world, guess, **options)
    i, _, N = world.planes(transform(fit.T, source))
    seen.append((fit.weakest, float(observability(transform(fit.T, source[i]), N)[0][0])))
    return fit


def stretch(sweeps, first, count):
    """(count - 1, 2): weakest and least of the last registration of every sweep but the first, which starts the map."""
    run, rows = odometry.Odometry(passes=2), []
    for k in range(first, first + count):
        seen.clear(); run.step(*odometry.read_sweep(sweeps[k]))
        if k > first: rows.append(seen[-1])
    return np.array(rows)


if __name__ == "__main__":
    odometry.register_to_map = watched; sweeps = SP.Sweeps("kb04")
    good, hard = stretch(sweeps, 1040, 100)[4:], stretch(sweeps, 2550, 135); before = hard[4:109]
    a, b, low = np.median(good[:, 1]), np.median(before[:, 1]), before[:, 1].min()
    verdict = "refuted" if low < 0.01 else "supported" if b >= a / 2 else "undecided"
    out = {"least_median_good": a, "least_median_before": b, "least_min_before": low, "weakest_median_before": np.median(before[:, 0]),
           "weakest_min_after": hard[115:, 0].min(), "verdict": verdict, "least_by_sweep_from_2551": hard[:, 1].round(4).tolist()}
    out = {k: v if isinstance(v, (str, list)) else round(float(v), 4) for k, v in out.items()}
    with open(sys.argv[1], "w") as f: json.dump(out, f, indent=1)
    print({k: v for k, v in out.items() if k[-4:] != "2551"})
