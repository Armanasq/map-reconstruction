"""Chapter 42, second worked question: the detectable roll of cam1 with more images than the page uses.

    python -W error -m labs.ch42.more_instants N [OUT.json]

Runs the cells of the page 02-a-question-this-data-cannot-answer.qmd up to its verdict with N instants in place of 340.
Known answer, written before the run: with N = 340 it prints what the page stores, a detectable difference of 0.16 degrees.
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs/42-open-problems-and-how-to-extend-this-work/02-a-question-this-data-cannot-answer.qmd"


def cells(n):
    text = PAGE.read_text().split("## The verdict")[0]
    code = [re.sub(r"  # <\d+>", "", c) for c in re.findall(r"^```\{python\}\n(.*?)^```", text, re.S | re.M) if "include: false" not in c]
    code = "\n".join(code)
    if code.count(", 340)") != 1:
        raise ValueError("the page no longer draws 340 instants")
    return code.replace(", 340)", f", {n})").replace("plt.show()", "plt.close()")


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    g = sys.modules["__main__"].__dict__       # the workers look the page's functions up there
    exec("import numpy as np\nimport matplotlib.pyplot as plt\nfrom pathlib import Path", g)
    exec(compile(cells(int(sys.argv[1])), PAGE.name, "exec"), g)
    if len(sys.argv) > 2:
        np = g["np"]; best, boot = g["best_rolls"](g["curves"], g["instants"]); ex = g["excess"]
        low, low_boot = g["best_rolls"](g["curves"], g["instants"], place=g["lowest"])
        Path(sys.argv[2]).write_text(json.dumps(dict(
            instants=int(sys.argv[1]), rolls_deg=[float(x) for x in best], rolls_se=[float(x) for x in boot.std(0)], excess_deg=float(ex(best)),
            detectable_deg=float(g["detectable"](ex(boot).std())), detectable_deg_lowest_value=float(g["detectable"](ex(low_boot).std())),
            by_size=dict(instants=g["numbers"], detectable_deg=[float(x) for x in g["smallest"]])), indent=1))
