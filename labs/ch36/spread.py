"""Chapter 36: how much the lab's full run changes when it is repeated.

    python -W error -m labs.ch36.spread OUT.json RUN_DIR [RUN_DIR ...]      each RUN_DIR holds the splat.json and run.json of one full run

The training does not repeat exactly on a graphics card, although the seeds are fixed (Section 36.6). OUT.json holds, for every
score, the mean, the standard deviation (n - 1), the smallest and the largest value, and the values of the single runs in the order given.
A run counts only if it is a full run whose checks have the verdicts of the others; anything else stops the script.
"""
import json, sys
from pathlib import Path
import numpy as np

SCORES = {"in_seq": ("psnr", "ssim", "lpips"), "out_seq": ("psnr", "ssim", "lpips"),
          "geometry": ("points", "points_before_region", "median_m", "precision_5cm", "recall_5cm", "f_5cm", "precision_10cm", "recall_10cm", "f_10cm")}


def verdicts(r):
    return {k: v["PASS"] for k, v in r.items() if isinstance(v, dict) and "PASS" in v} | {"G1b": r["G1"]["b"]["PASS"], "PASS": r["PASS"]}


def summary(values):
    x = np.array(values, float)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), min=float(x.min()), max=float(x.max()), values=[float(v) for v in x])


def main(out, dirs):
    if len(dirs) < 2:
        raise SystemExit("a spread needs at least two runs")
    runs = [json.loads((Path(d) / "splat.json").read_text()) for d in dirs]; recs = [json.loads((Path(d) / "run.json").read_text()) for d in dirs]
    for d, r, c in zip(dirs, runs, recs):
        if c["config"]["values"]["smoke"] or c["status"] != "ok" or verdicts(r) != verdicts(runs[0]) or c["config"] != recs[0]["config"]:
            raise SystemExit(f"{d}: not a full run with the settings and verdicts of the first")
    v = verdicts(runs[0])
    res = dict(runs=len(runs), code=[c["code"] for c in recs], passed=[k for k in v if v[k]], failed=[k for k in v if not v[k]], gaussians=summary([r["gaussians"] for r in runs]))
    for group, names in SCORES.items():
        res[group] = {n: summary([r[group][n] for r in runs]) for n in names}
    res["mean"] = {g: {n: res[g][n]["mean"] for n in names} for g, names in SCORES.items()}
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res["mean"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
