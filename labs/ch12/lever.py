"""What a trajectory score becomes when the estimate describes another point of the device (Chapter 12, Section 12.7).

    python -m labs.ch12.lever results/ch12/lever

The estimate is the reference trajectory of Keble College 04 itself, so it is perfect, but it describes a point moved by a
fixed offset in the frame of the device. Scored with the ATE (one rigid alignment) and the RPE over 1 s.

Known answers, written before the run: with no offset both scores are below 1e-6 m. On a made-up trajectory that stands still
at one place and turns once about its vertical axis, an offset of 7 cm across the axis leaves an ATE of exactly 7 cm (the
points form a circle around the only place the alignment can put the still device), and one along the axis leaves 0. At 1 degree
per pose, ten poses apart, its RPE is the chord 2 x 7 cm x sin(5 deg) = 12.2 mm (added after the first run, whose RPE differed
from that of a separate program, which had compared every 20th pose only).
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from recon3d import spires as SP
from recon3d.register import kabsch, transform


def shifted(T, offset):
    E = T.copy(); E[:, :3, 3] += T[:, :3, :3] @ np.asarray(offset, float); return E


def ate(G, E):
    A = kabsch(E[:, :3, 3], G[:, :3, 3], any_turn=True)
    return float(np.sqrt(np.mean(np.sum((transform(A, E[:, :3, 3]) - G[:, :3, 3]) ** 2, 1))))


def rpe(G, E, step):
    inv = np.linalg.inv; X = inv(inv(G[:-step]) @ G[step:]) @ (inv(E[:-step]) @ E[step:])
    return float(np.sqrt(np.mean(np.sum(X[:, :3, 3] ** 2, 1))))


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    still = np.tile(np.eye(4), (360, 1, 1)); still[:, :3, :3] = Rotation.from_rotvec(np.radians(np.arange(360))[:, None] * [0, 0, 1]).as_matrix()
    known = dict(across_m=ate(still, shifted(still, (0.07, 0, 0))), along_m=ate(still, shifted(still, (0, 0, 0.07))), rpe_ten_degrees_m=rpe(still, shifted(still, (0.07, 0, 0)), 10))
    t, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); grid = np.arange(t[0], t[-1], 0.1)
    G = SP.interp(t, T, grid); ok = np.isfinite(G[:, 0, 0]); assert ok.mean() > 0.99, "gaps in the reference"
    G = G[ok]; rows = {}
    for name, o in (("none", (0, 0, 0)), ("x", (.07, 0, 0)), ("y", (0, .07, 0)), ("z", (0, 0, .07))):
        E = shifted(G, o); rows[name] = dict(ate_m=ate(G, E), rpe_1s_m=rpe(G, E, 10))
    good = abs(known["across_m"] - .07) < 1e-9 and known["along_m"] < 1e-9 and abs(known["rpe_ten_degrees_m"] - 0.14 * np.sin(np.radians(5))) < 1e-9 and max(rows["none"].values()) < 1e-6
    res = dict(offset_m=0.07, poses=len(G), known_answers=known, known_answers_hold=bool(good), axis_of_the_device=rows)
    (out / "lever.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); return good


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
