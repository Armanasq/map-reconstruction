"""Chapter 40: does the tracker find old places by itself, because its map still holds the points of the first visit?

    python -W error -m labs.ch40.forget OUT_DIR keep          # the tracker as it is, 200 s of Keble College 04 from 95 s on
    python -W error -m labs.ch40.forget OUT_DIR forget        # the same, but map points older than 60 s are dropped
    python -W error -m labs.ch40.forget OUT_DIR loops         # close_loops() on the trajectory of `forget`
    python -W error -m labs.ch40.forget OUT_DIR sum           # judge the three and write forget.json
    add --smoke for 30 s with a memory of 5 s (no place is passed twice in it, so only V1 and V2b are judged)

A revisit is a pair of poses less than 1 m apart by the reference and more than 60 s apart in time, looked for among every tenth sweep.
Written before this program ran. Another program had already given 1.3 cm (keep) and 39.6 cm (forget) for the difference of the
position error between two visits, on the same sweeps. This is a repetition with new code, not a blind test.
Checks:
  V1  (known answer) with nothing forgotten the poses are those of recon3d.pipeline.Tracker, bit for bit, on the first 300 sweeps
  V2a at the revisits, `keep` finds at least 80 % of its map neighbours among points older than 60 s
  V2b when the map of `forget` last grew, none of the neighbours it finds was older than its memory
  V3  no sweep is refused in either run
Rule: the tracker recognises old places by itself if the difference between two visits is at least 10 cm in `forget` and at most a
fifth of that in `keep`. If `forget` stays below 5 cm, the explanation is wrong. In between: undecided.
Prediction for `loops`: closing loops on the trajectory of `forget` brings the difference between two visits below 5 cm.
"""
import json, sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from recon3d import pipeline as L, spires as SP
from recon3d.odometry import LocalMap, cube_number

FIRST, COUNT, LIFE = 950, 2000, 60.0


class Forgetful(LocalMap):
    """A LocalMap that also drops what is older than `life` seconds. Set `now` before every sweep."""

    def __init__(self, life):
        super().__init__()
        self.life, self.now, self.born = life, 0.0, np.zeros(0)

    def add(self, P, centre):
        P = np.vstack([self.points, P])
        born = np.r_[self.born, np.full(len(P) - len(self.born), self.now)]
        young = born >= self.now - self.life
        P, born = P[young], born[young]
        cube = cube_number(P, self.cell)
        order = np.argsort(cube, kind="stable")
        c = cube[order]
        keep = np.zeros(len(P), bool)
        keep[order] = np.arange(len(c)) - np.searchsorted(c, c) < self.limit
        keep &= np.linalg.norm(P - centre, axis=1) <= self.radius
        self.points, self.born = P[keep], born[keep]
        self.tree = cKDTree(self.points)


def follow(life, first, count, plain=False):
    sw, imu = SP.Sweeps("kb04"), SP.imu("kb04"); o = L.Tracker(imu, L.T_IMU_LIDAR); old = []
    if not plain:
        o.map = Forgetful(life)
    for k in range(first, first + count):
        P, t = L.read_sweep(sw[k]); now = float(np.median(t)); o.map.now = now; o.step(P, t)
        if o.states and k % 10 == 0 and not plain:                     # how old are the map points next to this sweep?
            x = o.states[-1]; Q = L.transform(L.T_IMU_LIDAR, P)[::50] @ x.R.T + x.p; d, j = o.map.tree.query(Q, 8, distance_upper_bound=1.0)
            age = now - o.map.born[j[np.isfinite(d[:, -1])]]; old.append((o.times[-1], np.mean(age > LIFE), age.max() - (now - o.map.born.max())))
    z = L.found(o); return dict(t=z["t"], raw=z["poses"], X=L.levelled(z["poses"], z["gravity"][-1]), refused=len(z["refused"]), old=np.array(old))


def visits(t, X):
    """ATE, and at the revisits: how many, the error at one, and by how much it differs from the error at the other (m)."""
    ref = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); A, e = L.against_reference(t, X, ref); G = SP.interp(*ref, t)[:, :3, 3]
    k = np.flatnonzero(np.isfinite(G[:, 0]))[::10]; g = G[k]; err = L.transform(A, X[k, :3, 3]) - g; size = lambda v: float(np.median(np.linalg.norm(v, axis=1))) if len(v) else None
    i, j = np.nonzero((np.linalg.norm(g[:, None] - g, axis=2) < 1) & (t[k][:, None] - t[k] > 60))
    return dict(ate_m=float(np.sqrt(np.nanmean(e**2))), pairs=len(i), error_m=size(err[i]), difference_m=size(err[i] - err[j])), k[i]


def main(out, what, smoke):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); count, life = (300, 5.0) if smoke else (COUNT, LIFE)
    if what in ("keep", "forget"):
        z = follow(1e9 if what == "keep" else life, FIRST, count)
        if what == "keep":
            z["plain"] = follow(0, FIRST, 300, plain=True)["raw"]
        L.write(out / f"{what}.npz", **z); return
    a, b = (dict(np.load(out / f"{n}.npz")) for n in ("keep", "forget"))
    if what == "loops":
        s = L.Settings(gap=5.0) if smoke else L.Settings(); placed = L.Placed(SP.Sweeps("kb04"), SP.imu("kb04"), b["t"], b["X"])
        L.write(out / "loops.npz", **L.close_loops(s, placed)); return
    c = dict(np.load(out / "loops.npz")); r = {}
    for name, t, X in (("keep", a["t"], a["X"]), ("forget", b["t"], b["X"]), ("loops", b["t"], c["X"])):
        r[name], at = visits(t, X)
        if name != "loops":
            old = (a if name == "keep" else b)["old"]; here = old[np.isin(np.round(old[:, 0], 2), np.round(t[at], 2))]
            r[name] |= dict(old_neighbours=float(np.median(here[:, 1])) if len(here) else None, oldest_s=float(old[:, 2].max()), refused=int((a if name == "keep" else b)["refused"]))
    r["loops"] |= dict(candidates=len(c["shares"]), verified=len(c["ends"]), used=int(np.sum(c["weights"] > 0)))
    r["V1"] = bool(np.array_equal(a["plain"], a["raw"][:len(a["plain"])])); r["V2b"] = bool(r["forget"]["oldest_s"] <= life + 1e-6); r["V3"] = r["keep"]["refused"] == r["forget"]["refused"] == 0
    if not smoke:
        r["V2a"] = r["keep"]["old_neighbours"] >= 0.8; x, y = r["keep"]["difference_m"], r["forget"]["difference_m"]
        r["verdict"] = "recognises old places" if y >= 0.10 and x <= y / 5 else "wrong explanation" if y < 0.05 else "undecided"; r["prediction_loops"] = r["loops"]["difference_m"] < 0.05
    (out / "forget.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--smoke" in sys.argv)
