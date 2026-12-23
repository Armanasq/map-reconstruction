"""Chapter 35: the two fields of the hands-on page again, with other photographs held out and other random numbers.

    python -W error -m labs.ch35.repeats OUT.json [--smoke | --next]

The page shows one run: photograph 820 held out, seed 0. This program takes the code of the page as it is printed there
and changes two things, the photograph that is held out and the seed of the fit. The stretch of wall and its coordinates
stay the same, so the runs say how much the result depends on the draw and the photograph, not on the wall.

Written before the first run (23 December):
 K (known answer) photograph 820 with seed 0 gives the numbers stored on the page: 17.9 and 23.2 dB on the held-out
   photograph, half depth 0.930 and 0.059 m
 Prediction: in every run the returns gain at least 3 dB and make the median error of the half depth at least five times
   smaller. (For photograph 818 with seed 1 an independent check had already found 14.2 and 23.2 dB, 0.996 and 0.066 m.)
Smoke: photograph 820, seed 0, alone. Full: four runs. --next does one that is missing and stops, and the last one writes OUT.json.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

DOCS = Path(__file__).resolve().parents[2] / "docs"
RUNS = [(820, 0), (820, 1), (818, 1), (822, 2)]


def cells(page):
    """The Python cells of a page, without the marks that point to its notes."""
    found = re.findall(r"^```\{python\}\n(.*?)^```", (DOCS / page).read_text(), re.S | re.M)
    return [re.sub(r"  # <\d+>", "", c) for c in found]


def pick(cells_, *starts):
    out = []
    for s in starts:
        hit = [c for c in cells_ if re.search("^" + re.escape(s), c, re.M)]
        assert len(hit) == 1, (s, len(hit)); out.append(hit[0])
    return out


def with_held(code, held):
    """Hold out another photograph, after the wall has been set up around photograph 820."""
    line = "wall = R.Facade()\n"; assert code.count(line) == 1
    return code.replace(line, line + f"R.HELD = {held}\nR.TRAIN = tuple(i for i in range(816, 825) if i != {held})\n")


def run(held, seed):
    code = "\n".join(pick(cells("35-neural-radiance-fields/00-hands-on.qmd"), "wall = R.Facade()", "def fit(", "def judge(", "fields, verdicts"))
    assert code.count("default_rng(0)") == 1
    space = {}; exec(with_held(code, held).replace("default_rng(0)", f"default_rng({seed})"), space); out = dict(held=held, seed=seed)
    for name, (own, _, new, _, half) in space["verdicts"].items():
        out[name] = dict(own_dB=float(own), held_dB=float(new), half_depth_m=float(np.nanmedian(np.abs(half))),
                         within_10cm=float(np.mean(np.abs(half) < 0.1)), no_half_depth=float(np.isnan(half).mean()))
    return out


def collect(run, path, option):
    """The rows of all runs, or None if some are still missing after this one."""
    if option == "--smoke":
        return [run(*RUNS[0])]
    part = Path(str(path) + ".part"); rows = json.loads(part.read_text()) if part.exists() else []
    for held, seed in RUNS[len(rows):]:
        rows.append(run(held, seed)); part.write_text(json.dumps(rows)); print(json.dumps(rows[-1]), flush=True)
        if option == "--next":
            break
    return rows if len(rows) == len(RUNS) else None


def main(path, option=""):
    rows = collect(run, path, option)
    if rows is None:
        return
    a, b = "photographs", "photographs and returns"; f = rows[0]
    res = dict(runs=rows, K=bool(abs(f[a]["held_dB"] - 17.9) <= 0.06 and abs(f[b]["held_dB"] - 23.2) <= 0.06
                                 and abs(f[a]["half_depth_m"] - 0.930) <= 6e-4 and abs(f[b]["half_depth_m"] - 0.059) <= 6e-4))
    res["gain_dB"] = [r[b]["held_dB"] - r[a]["held_dB"] for r in rows]; res["times_smaller"] = [r[a]["half_depth_m"] / r[b]["half_depth_m"] for r in rows]
    res["prediction"] = min(res["gain_dB"]) >= 3 and min(res["times_smaller"]) >= 5
    Path(path).write_text(json.dumps(res, indent=1)); print({k: v for k, v in res.items() if k != "runs"})


if __name__ == "__main__":
    main(*sys.argv[1:])
