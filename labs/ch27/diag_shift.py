"""Chapter 27: why does a registration shift when its sweeps are not de-skewed?

    python -W error -m labs.ch27.diag_shift OUT_JSON [--smoke]
    python -W error -m labs.ch27.diag_shift OUT_JSON --again       # only the statistics, from the stored pairs

Prediction without a free number. A point p measured at time tau from the middle of the sweep, on a sensor that turns at w
and moves at v (both in its own frame), is recorded at p - tau (w x p + v). A second sweep that sees the same surface point
in the same direction records it at the same tau. The two distortions differ by tau (dw x p + dv), where dw, dv is the
CHANGE of the motion between the sweeps; a constant motion cancels. Point-to-plane ICP then moves by the step x that best
undoes this field along the normals n:   (A^T A) x = -A^T [n . tau (dw x p + dv)],  A = rows (p x n, n).
For walls all round at distance r and a turn about the vertical, tau runs with the azimuth from -T/2 to T/2, and the mean
of the field is a shift of r T dw / (2 pi) towards or away from the seam of the sweep: 5 cm for 10 m, 0.1 s, 0.3 rad/s.

Pairs. Keble College 04, sweeps one apart. The check that proposed the cause had looked at 120 pairs of this walk. Tested here:
120 pairs half way between those, and 120 of Keble College 03, a walk not looked at. Smoke: 6 + 6 of them.
Everything is measured against the registration of the same two sweeps de-skewed with the reference, in the target's frame.

Tests, written before the first run:
 S1 (known answer, by hand) a synthetic ring of vertical walls, r = 10 m, T = 0.1 s, dw = 0.3 rad/s about z: the prediction
    is a shift of 10 x 0.1 x 0.3 / (2 pi) = 4.77 cm to 2 %, with no turn
 S2 (accounting) a sweep distorted by its own twist from the reference and undone again returns to 1e-9 m
 H  the change of motion is the main cause of the shift if, on each walk, (a) the prediction explains more than half of the
    variance of the sideways and of the vertical shift (R^2 > 0.5 with no fitted number), and (b) giving both sweeps the
    same distortion, that of their mean motion, brings the median shift below a third of that with half the change each
    way. If (a) fails on either walk the cause stays open.
 Control: the same prediction with the pairs exchanged at random must have R^2 < 0.
Expected from that check's fit: the sideways and the vertical shift are predicted, the forward shift and the yaw are not.
History: the first smoke run passed S1, S2 and H and failed the control on Keble College 03 (R^2 0.86 and 0.67 for one random
exchange). Cause: that draw left 2 of the 6 pairs in place, one of them the pair with the largest shift, which makes most of the
variance; over all exchanges of these 6 that move every pair the mean is -0.9 and -1.5. The control now is the mean over 200
exchanges in which no pair keeps its place. The limit is unchanged.
Added after the full run (--again): how well the prediction fits the pairs with half the change each way, whose motion is
constant within each sweep. What the prediction misses on the recorded pairs beyond that is motion that changes within a sweep.
Answerability: with 120 pairs a rank correlation of 0.26 is found with 80 % power; the correlation expected is near 0.8.
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.stats import spearmanr
from scipy.spatial.transform import Rotation

from recon3d import spires as SP
from recon3d.cloud import thin
from recon3d.register import icp, normals, plane_system

M = SP.T_BASE_LIDAR; _G = {}; AXES = ("turn x", "turn y", "turn z", "shift x", "shift y", "shift z")


def vec(T):
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def moved(p, tau, x):
    """p after each point's own motion exp(tau x), x = (turn rate, speed), to first order in the speed."""
    return Rotation.from_rotvec(tau[:, None] * x[:3]).apply(p) + tau[:, None] * x[3:]


def shift_predicted(p, tau, n, change):
    """The step (turn, shift) that point-to-plane ICP takes when the target is distorted by -tau (dw x p + dv) more than the source."""
    field = tau[:, None] * (np.cross(change[:3], p) + change[3:]); _, A = plane_system(p, p, n)
    return np.linalg.solve(A.T @ A, -A.T @ np.einsum("ij,ij->i", n, field))


def _open(key):
    ts, T = SP.tum(SP.seq_dir(key) / "processed/trajectory/gt-tum.txt"); _G.update(sw=SP.Sweeps(key), ts=ts, T=T)


def load(i):
    """One sweep: true points in the LiDAR frame at its median time, raw points, times from the median, pose, twist."""
    a = _G["sw"][i]; a = a[~SP.dual_duplicate_mask(a)]; ts, T = _G["ts"], _G["T"]; d = SP.deskew(a, ts, T)
    if len(d["p"]) == 0:
        return None
    m = np.median(d["t"]); G, before, after = SP.interp(ts, T, [m, m - .05, m + .05]) @ M
    if not np.isfinite(G + before + after).all():
        return None
    raw = SP.xyz(a)[d["keep"]].astype(float)
    return dict(true=(d["p"] - G[:3, 3]) @ G[:3, :3], raw=raw, tau=d["t"] - m, G=G, x=vec(np.linalg.inv(before) @ after) / 0.1)


def pair(i):
    s, t = load(i), load(i + 1)
    if s is None or t is None:
        return None
    ref = np.linalg.inv(t["G"]) @ s["G"]; mean, change = (s["x"] + t["x"]) / 2, t["x"] - s["x"]

    def fit(a, b):
        b = thin(b); return icp(thin(a), b, ref, target_normals=normals(b), iterations=100).T
    undone = lambda q, x: Rotation.from_rotvec(-q["tau"][:, None] * x[:3]).apply(q["true"] - q["tau"][:, None] * x[3:])     # inverse of moved()
    base = fit(s["true"], t["true"]); out = dict(i=int(i), change=change.tolist(), mean=mean.tolist())
    for name, a, b in (("raw", s["raw"], t["raw"]), ("mean motion in both", undone(s, mean), undone(t, mean)), ("half the change each way", undone(s, -change / 2), undone(t, change / 2))):
        out[name] = vec(fit(a, b) @ np.linalg.inv(base)).tolist()
    cell = np.floor(t["true"] / 0.2).astype(np.int64); _, one = np.unique(cell, axis=0, return_index=True); p = t["true"][one]
    out["predicted"] = shift_predicted(p, t["tau"][one], normals(p), change).tolist()
    out["roundtrip"] = float(np.abs(moved(undone(t, mean), t["tau"], mean) - t["true"]).max())
    return out


def by_hand():
    """S1: ring of vertical walls, one point per degree and height; the seam at azimuth 180 deg."""
    a = np.radians(np.arange(-179.5, 180)); z = np.arange(-2., 3); a, z = (v.ravel() for v in np.meshgrid(a, z)); r = 10.0
    p = np.c_[r * np.cos(a), r * np.sin(a), z]; n = np.c_[np.cos(a), np.sin(a), 0 * a]
    # a round wall cannot hold a turn and feels only the radial part of the field, so each point also gets the two other normals
    p, n, tau = np.vstack([p] * 3), np.vstack([n, np.c_[-np.sin(a), np.cos(a), 0 * a], np.tile([0, 0, 1.], (len(a), 1))]), np.tile(a, 3) * .1 / (2 * np.pi)
    return shift_predicted(p, tau, n, np.r_[0, 0, .3, 0, 0, 0]).tolist(), r * .1 * .3 / (2 * np.pi)


def judge(rows):
    Y, P, C, H = (np.array([r[k] for r in rows]) for k in ("raw", "predicted", "change", "half the change each way")); g = np.random.default_rng(0)
    r2 = lambda y, p: 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2); size = lambda k: np.array([np.linalg.norm(r[k][3:]) for r in rows])
    turn = lambda k: np.degrees([np.linalg.norm(r[k][:3]) for r in rows]); boot = []
    for _ in range(2000):
        j = g.integers(0, len(Y), len(Y)); boot.append([r2(Y[j, a], P[j, a]) for a in range(6)])
    moves = [q for q in (g.permutation(len(Y)) for _ in range(2000)) if (q != np.arange(len(Y))).all()][:200]; lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    left = np.linalg.norm(Y[:, 3:] - P[:, 3:], axis=1)
    return dict(pairs=len(rows), median_shift_cm={k: float(np.median(size(k)) * 100) for k in ("raw", "mean motion in both", "half the change each way", "predicted")},
                median_turn_deg={k: float(np.median(turn(k))) for k in ("raw", "mean motion in both", "half the change each way", "predicted")},
                shift_left_after_prediction_cm=float(np.median(left) * 100),
                R2={a: [round(float(v), 3) for v in (r2(Y[:, k], P[:, k]), lo[k], hi[k])] for k, a in enumerate(AXES)},
                R2_if_motion_within_a_sweep_is_constant={a: round(float(r2(H[:, k], P[:, k])), 3) for k, a in enumerate(AXES)},
                R2_exchanged={a: round(float(np.mean([r2(Y[:, k], P[q, k]) for q in moves])), 3) for k, a in enumerate(AXES)},
                rank={a: round(float(spearmanr(Y[:, k], P[:, k])[0]), 3) for k, a in enumerate(AXES)},
                rank_of_shift_with={n: round(float(spearmanr(size("raw"), np.linalg.norm(v, axis=1))[0]), 3) for n, v in (
                    ("change of turning rate", C[:, :3]), ("change of speed", C[:, 3:]), ("turning rate", np.array([r["mean"][:3] for r in rows])), ("speed", np.array([r["mean"][3:] for r in rows])))},
                median_change_of_turning_rate_deg_s=float(np.degrees(np.median(np.linalg.norm(C[:, :3], axis=1)))), roundtrip_m=max(r["roundtrip"] for r in rows))


if __name__ == "__main__":
    smoke, old = "--smoke" in sys.argv, json.loads(Path(sys.argv[1]).read_text())["rows"] if "--again" in sys.argv else None; x, hand = by_hand(); res = dict(by_hand=dict(step=x, shift_expected=hand), walks={}, rows={})
    s1 = abs(np.linalg.norm(x[3:]) / hand - 1) < .02 and np.linalg.norm(x[:3]) < 1e-4; print("S1", s1, np.round(x, 5), hand)
    for key in ("kb04", "kb03"):
        if old:
            rows = old[key]
        else:
            n = len(SP.Sweeps(key)); at = np.linspace(200, n - 300, 120).astype(int) + (n - 500) // 240
            with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2")), initializer=_open, initargs=(key,)) as pool:
                rows = [r for r in pool.map(pair, at[::20] if smoke else at) if r is not None]
        res["rows"][key] = rows; j = res["walks"][key] = judge(rows)
        j["H"] = bool(min(j["R2"]["shift y"][0], j["R2"]["shift z"][0]) > .5 and j["median_shift_cm"]["mean motion in both"] < j["median_shift_cm"]["half the change each way"] / 3)
        j["control"] = bool(max(j["R2_exchanged"][a] for a in ("shift y", "shift z")) < 0)
    res["checks"] = dict(S1=bool(s1), S2=bool(max(w["roundtrip_m"] for w in res["walks"].values()) < 1e-9), H=[w["H"] for w in res["walks"].values()], control=[w["control"] for w in res["walks"].values()])
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True); Path(sys.argv[1]).write_text(json.dumps(res, indent=1)); print(json.dumps(dict(res["walks"], checks=res["checks"]), indent=1))
