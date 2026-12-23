"""Chapter 10: which rings and ranges carry the excess of the head's speed.

    python -m labs.ch10.head_speed OUT_DIR [--smoke]

The page "Start here" measures the head's speed as the slope of azimuth over time on ring 20 and finds a few sweeps
above 3,600 deg/s by more than 2 %. Azimuth is measured against the sensor's own housing, so the carrier's turning
cannot enter it. Two causes that would lie in the returns can be excluded: a single bad channel, and returns from the rig
itself. The slope is computed for rings 15, 20 and 30, with all returns and with those beyond 1 m, on the 100 sweeps of
each recording that the page uses.
Rules, written before the run
 H0 (known answer) on made-up sweeps with heads of 3,600 and 3,700 deg/s the slope is found within 0.01 deg/s.
 H1 if one channel were at fault, the three rings would disagree by more than 10 deg/s in the sweeps out of range.
 H2 if near returns were at fault, leaving them out would move the slope by more than 10 deg/s in those sweeps.
Neither can tell a faster motor from a clock that runs slow: both change the slope of every ring alike.
"""
import json, sys
from pathlib import Path
import numpy as np
from recon3d import spires
from recon3d.pcd import xyz
from recon3d.runrec import RunRecord

RINGS = (15, 20, 30)


def slope(az, t):
    o = np.argsort(t); return float(np.degrees(np.polyfit(t[o] - t[o][0], np.unwrap(az[o]), 1)[0]))


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); g = np.random.default_rng(0)
    with RunRecord(out, dict(rings=RINGS, sweeps=10 if smoke else 100), []) as rec:
        t = np.sort(g.uniform(0, 0.1, 600)); made = {v: slope(np.angle(np.exp(-1j * np.radians(v) * t)), t) for v in (3600, 3700)}
        res = dict(H0=dict(found=made, PASS=bool(all(abs(-s - v) < 0.01 for v, s in made.items())))); rows = []
        for key in ("kb04", "kb03", "oq01"):
            S = spires.Sweeps(key)
            for i in np.linspace(0, len(S) - 1, 100).astype(int)[::10 if smoke else 1]:
                a = S[i]; p = xyz(a).astype(float); r = np.linalg.norm(p, axis=1); az = np.arctan2(p[:, 1], p[:, 0]); t = a["timestamp"] - a["timestamp"].min()
                ok = np.isfinite(r) & (r > 0); q = [[abs(slope(az[m], t[m])) for m in ((a["ring"] == k) & ok & (r > r0) for k in RINGS)] for r0 in (0, 1)]
                rows.append(dict(key=key, sweep=int(i), all=q[0], beyond_1m=q[1], duration=float(t.max())))
        bad = [w for w in rows if abs(w["all"][1] - 3600) >= 72]
        res.update(out_of_range=bad, H1=dict(largest_ring_spread=max((float(np.ptp(w["all"])) for w in bad), default=None)),
                   H2=dict(largest_shift=max((float(np.abs(np.subtract(w["all"], w["beyond_1m"])).max()) for w in bad), default=None)), sweeps=len(rows),
                   others_max_spread=max(float(np.ptp(w["all"])) for w in rows if w not in bad))
        rec.extra["PASS"] = res["PASS"] = res["H0"]["PASS"]; (out / "head_speed.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
