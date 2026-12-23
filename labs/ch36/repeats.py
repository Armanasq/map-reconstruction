"""Chapter 36: the two starts of Section 36.3 again, with other photographs held out and other random numbers.

    python -W error -m labs.ch36.repeats OUT.json [--smoke | --next]

As labs/ch35/repeats.py: the code of the page, with another photograph held out and another seed for the choice of the
clouds and of the photographs in the fit. It also separates two things that one median mixes. A return has a depth only
if half of the light stops on its ray, and more rays have one after the fit than before. So the errors before and after
the fit are also compared on the returns that have a depth both times.

Written before the first run (23 December):
 K (known answer) photograph 820 with seed 0 gives the numbers stored on the page: 27.4 and 21.6 dB, 0.034 and 0.441 m
 Prediction: in every run the start on returns is at least 3 dB better on the held-out photograph and its median depth
   error at least five times smaller. (For photograph 818 with seed 1 an independent check had already found 26.8 and
   20.2 dB, 0.031 and 0.480 m.)
Smoke: photograph 820, seed 0, alone. Full: four runs.
"""
import json
import sys
from pathlib import Path

import numpy as np

from labs.ch35.repeats import cells, collect, pick, with_held


def run(held, seed):
    code = "\n".join(pick(cells("36-gaussian-splatting/36-03-combining-lidar-and-images-in-one-splatting-model.qmd"), "wall = R.Facade()",
                          "class Clouds", "def fit(", "def judge(", "models, verdicts"))
    assert code.count("default_rng(0)") == 1 and code.count("seed=0") == 1
    code = with_held(code, held).replace("default_rng(0)", f"default_rng({seed})").replace("seed=0", f"seed={seed}")
    space = {}; exec(code, space); V, out = space["verdicts"], dict(held=held, seed=seed, returns=len(space["z_true"]))
    for name in ("on returns", "at random"):
        own, new, _, off = V[name]; before = V[name + ", start"][3]; common = np.isfinite(before) & np.isfinite(off)
        out[name] = dict(own_dB=float(own), held_dB=float(new), depth_m=float(np.nanmedian(off)), within_10cm=float(np.mean(off < 0.1)),
                         no_depth=float(np.isnan(off).mean()), no_depth_at_start=float(np.isnan(before).mean()), common=int(common.sum()),
                         common_start_m=float(np.median(before[common])), common_end_m=float(np.median(off[common])))
    return out


def main(path, option=""):
    rows = collect(run, path, option)
    if rows is None:
        return
    a, b = "at random", "on returns"; f = rows[0]
    res = dict(runs=rows, K=bool(abs(f[a]["held_dB"] - 21.6) <= 0.06 and abs(f[b]["held_dB"] - 27.4) <= 0.06
                                 and abs(f[a]["depth_m"] - 0.441) <= 6e-4 and abs(f[b]["depth_m"] - 0.034) <= 6e-4))
    res["gain_dB"] = [r[b]["held_dB"] - r[a]["held_dB"] for r in rows]; res["times_smaller"] = [r[a]["depth_m"] / r[b]["depth_m"] for r in rows]
    res["prediction"] = min(res["gain_dB"]) >= 3 and min(res["times_smaller"]) >= 5
    Path(path).write_text(json.dumps(res, indent=1)); print({k: v for k, v in res.items() if k != "runs"})


if __name__ == "__main__":
    main(*sys.argv[1:])
