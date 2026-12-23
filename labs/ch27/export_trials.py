"""Chapter 27, Exercise 5: the lab's 115,200 trials in a small file, so that the basin table can be computed again without the 2.5 hour run.

    python -m labs.ch27.export_trials runs/ch27/full/pairs.json results/ch27/full/trials.npz

One row per trial: method (0 to 3: point-to-point, point-to-plane, generalised ICP, NDT), sweeps apart, turned (0: start shifted by
`start` metres, 1: turned by `start` degrees), start, and the distance (m) and angle (deg) between the end pose and the method's
own answer from the reference start. Printed: the share of verdicts of the lab that the file gives back at 5 cm and 0.5 deg."""
import json, sys
import numpy as np

METHODS = ("p2p", "p2l", "gicp", "ndt")
if __name__ == "__main__":
    t = [(METHODS.index(m), p["k"], kind == "r", start, e, a, ok) for p in json.load(open(sys.argv[1])) if p for m, kind, start, _, e, a, ok in p["trials"]]
    m, k, turned, start, e, a, ok = (np.array(c) for c in zip(*t))
    d = dict(method=m.astype("i1"), apart=k.astype("i1"), turned=turned, start=start.astype("f4"), metres=e.astype("f4"), degrees=a.astype("f4"))
    np.savez_compressed(sys.argv[2], **d); print(len(m), "trials; same verdict for", np.mean(((d["metres"] < .05) & (d["degrees"] < .5)) == ok))
