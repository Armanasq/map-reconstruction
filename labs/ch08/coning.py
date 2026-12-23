"""Error of adding up gyroscope samples in one vector, with and without the coning correction (Chapter 8, programming exercise).

    python -m labs.ch08.coning OUT.json

The gyroscope of Keble College 04 in pieces of 40 samples (0.1 s). Reference: the turns of the 40 samples multiplied one by one.
Known answer: a turn about a fixed axis has no coning, so both vectors must then equal the product to 1e-6 degrees (the angle of a tiny rotation is read off with about that much round-off).
"""
import json, re, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from recon3d import spires as SP


def product(b):
    R = Rotation.identity(len(b))
    for k in range(b.shape[1]):
        R = R * Rotation.from_rotvec(b[:, k])
    return R


def solution():
    """The function as the exercise prints it, so that the record belongs to the page's code."""
    page = next(Path(__file__).resolve().parents[2].glob("docs/08-*/exercises.qmd")).read_text()
    code = next(c for c in re.findall(r"```\{\.python \.solution\}\n(.*?)```", page, re.S) if "def sweep_turns" in c)
    space = {}; exec(code, space); return space["sweep_turns"]


def measure(b, f):
    R = product(b); out = {}
    for name, v in (("plain sum", b.sum(1)), ("corrected", f(b))):
        e = np.degrees((R.inv() * Rotation.from_rotvec(v)).magnitude())
        out[name] = dict(sweep_median_deg=float(np.median(e)), sweep_max_deg=float(e.max()),
                         walk_end_deg=float(np.degrees(Rotation.from_matrix(_chain(R.as_rotvec()).T @ _chain(v)).magnitude())))
    return out


def _chain(v):
    A = np.eye(3)
    for r in Rotation.from_rotvec(v).as_matrix():
        A = A @ r
    return A


if __name__ == "__main__":
    f = solution(); fixed = np.random.default_rng(0).normal(0, .01, (50, 40, 1)) * [0.6, 0, 0.8]
    known = measure(fixed, f); ok = all(m["sweep_max_deg"] < 1e-6 for m in known.values()); print("known answer, fixed axis:", "PASS" if ok else "FAIL", known)
    t, _, g = SP.imu("kb04"); n = len(g) // 40 * 40
    out = dict(known_answer=dict(PASS=ok, **known), pieces=n // 40, walk=measure((g[:n] * np.median(np.diff(t))).reshape(-1, 40, 3), f)); print(json.dumps(out["walk"], indent=1))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
