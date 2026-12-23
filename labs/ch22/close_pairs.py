"""How many pairs of echoes closer than 25 cm should two merging pulses of half a metre give in the whole walk?

    python -W error -m labs.ch22.close_pairs OUT.json

Two equal pulses split when their distance passes 2 sigma, and just above it the maxima are arbitrarily close: their
separation grows as 2 sigma sqrt(6 e) for a distance 2 sigma (1 + e). Such pairs need the right step and nearly equal shares of
the light, so they are rare. The number is an estimate of the size only: edges per centimetre of step from the lab's histogram
of separations between 1.5 and 3 m, where a pair keeps its two echoes; edge at a random place in a round beam.
Known answers: the formula above for equal pulses; the 0.383 and 0.627 m that Section 22.4 prints for a distance of 1.01 m.
"""
import json, sys
from pathlib import Path
import numpy as np
from recon3d.firing import echoes


def main(path):
    rec = json.loads((Path(__file__).parents[2] / "results/ch22/firing/full/firing_model.json").read_text())["measured"]["separation_hist"]
    edge, count = np.array(rec["edges_m"]), np.array(rec["counts"]); m = (edge[:-1] >= 1.5) & (edge[1:] <= 3.0); per_m = count[m].sum() / (edge[1:][m] - edge[:-1][m]).sum()
    u = np.linspace(-1, 1, 4001)[1::2]; q = (np.arccos(u) - u * np.sqrt(1 - u**2)) / np.pi; per_m = per_m / np.mean((q > 0.05) & (q < 0.95))
    out = dict(edges_per_m=per_m, observed=39, formula={}, expected={})
    for e in (1e-4, 1e-3, 1e-2):
        x = echoes([0, 1 + e], [1, 1]); out["formula"][str(1 + e)] = [float(np.ptp(x)), float(np.sqrt(6 * e))]
    x = echoes([0, 1.01], [1, 1]); out["K_1.01"] = x.round(3).tolist()
    middle = q[np.abs(q - 0.5) < 0.1]
    for pulse in (0.45, 0.5, 0.6, 0.7):
        step = pulse / 500; steps = 2 * pulse + step * (np.arange(40) + 0.5)                     # beyond 2 sigma + 8 % no pair is this close
        close = sum(1 for g in steps for s in middle if 0 < np.ptp(echoes([0, g], [s, 1 - s], pulse)) < 0.25)
        out["expected"][str(pulse)] = float(per_m * step * close / len(q))
    Path(path).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
