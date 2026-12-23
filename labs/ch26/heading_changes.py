"""How much the heading error of the hands-on page changes over 1, 10 and 60 s (Chapter 26, Exercises 6 and 10).

    python -m labs.ch26.heading_changes OUT.json

Runs the cells of the hands-on page up to its errors against the reference (Keble College 04), so the record belongs to the page's
code, and gives the RMS change over 1 s and the correlation of neighbouring changes to the reasoning of Exercise 10.
Known answer, checked first: 200,000 made-up seconds with random steps of 0.10 deg and reading noise of 0.14 deg give
RMS changes of sqrt(0.10^2 k + 2 * 0.14^2) over k s and a correlation of -0.14^2 / (0.10^2 + 2 * 0.14^2) = -0.40.
"""
import json, os, re, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SPANS = (1, 10, 60)


def changes(e):
    d = np.diff(e)
    return dict(rms_deg={k: float(np.sqrt(np.mean((e[k:] - e[:-k]) ** 2))) for k in SPANS}, correlation=float(np.corrcoef(d[1:], d[:-1])[0, 1]))


def main():
    g = np.random.default_rng(0)
    made = changes(np.cumsum(g.normal(0, 0.10, 200_000)) + g.normal(0, 0.14, 200_000))
    wanted = dict(rms_deg={k: (0.01 * k + 2 * 0.14**2) ** 0.5 for k in SPANS}, correlation=-0.14**2 / (0.01 + 2 * 0.14**2))
    K1 = dict(PASS=all(abs(made["rms_deg"][k] / wanted["rms_deg"][k] - 1) < 0.03 for k in SPANS) and abs(made["correlation"] - wanted["correlation"]) < 0.02,
              found=made, expected=wanted); print("known answer:", K1)
    if not K1["PASS"]: sys.exit("the known answer failed")

    page = ROOT / "docs/26-state-estimation/00-hands-on.qmd"; plt.show = plt.close
    os.chdir(ROOT)  # as a reader does
    for cell in re.findall(r"^```\{python\}\n(.*?)^```", page.read_text(), re.S | re.M):
        if "_setup.py" in cell: continue
        exec(cell, globals())  # its worker processes look the functions up in the main module
        if "both" in globals(): break
    seconds = np.flatnonzero(globals()["inside"])
    if not np.all(np.diff(seconds) == 1): print("seconds without a reference inside the walk:", int(np.sum(np.diff(seconds) - 1)))
    real = changes(globals()["both"])
    rms, rho = round(real["rms_deg"][1], 2), round(real["correlation"], 2)  # as the exercise prints them
    q, r = (1 + 2 * rho) * rms**2, -rho * rms**2
    out = dict(K1=K1, headings=len(globals()["both"]), real=real, exercise10=dict(sd_step_deg=q**0.5, sd_reading_deg=r**0.5, predicted_10s_deg=(10 * q + 2 * r) ** 0.5))
    print(real, out["exercise10"]); Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
