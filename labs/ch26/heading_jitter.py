"""Where the second-to-second error of the gyroscope's heading comes from (Chapter 26, Exercise 7).

    python -W error -m labs.ch26.heading_jitter OUT.json

The heading of the hands-on page is the angular rate integrated about an axis that needs the up direction. The page takes that
direction from the accelerometer (mean over 1 s) and compares the result with the reference trajectory at whole seconds,
interpolating between its poses. Four suspects, changed one at a time:
 up        the up direction from the reference instead of the accelerometer
 between   the comparison made at the time of a reference pose instead of between two poses
 clock     a constant time offset between the two, the one within +-30 ms that makes the change over 1 s smallest
 sensor    the noise of the gyroscope itself, from the density of Section 8.2
What is left with all of them removed is error of the reference's own heading, or motion that neither records.

A separate check had run `up` and `sensor` before (1 s: 0.245 -> 0.200 deg, 60 s: 0.55 -> 0.26 deg), so those are a repeat.
Written before the first run of the other two:
 K1 (known answer) an error of white noise with 0.14 deg per reading gives a change of 0.198 deg over any span and a
    correlation of -0.5 between neighbouring changes; a random walk of 0.10 deg a step gives 0.10 deg, 0.32 deg over 10 and
    a correlation of 0
 K2 the page's own comparison gives the changes of heading_changes.json to 0.01 deg
 `between` is a cause if it lowers the change over 1 s by a third or more; `clock` likewise
First run: K2 failed (0.217, 0.375, 1.26 deg for 0.246, 0.336, 0.457) and `between` missed its third by a hair (0.217 -> 0.146), with
the up direction from the reference 0.164 -> 0.030. The run had read the heading at the wrong moments (full seconds after the first
reading, where the page takes full seconds of the clock) and had left the constant bias in. Now the page's own cells give the
moments and the headings, and a constant drift is taken out of the gyroscope's. Rules unchanged. Added before the second run:
 K3 (by hand) reading a heading on the straight line between two poses, tau apart, misses a (f tau)((1 - f) tau) / 2 for an angular
    acceleration a. With the RMS of a from the gyroscope and the real gaps this predicts what `between` removes, to 20 %
 N1 the squared errors of all headings with their full covariance (Exercise 6) add up to their number to within two standard
    deviations, 679 +- 74, with the comparison made at the poses. The page's own comparison gives 4,254
"""
import json, os, re, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from recon3d import spires as SP

SPANS = (1, 10, 60); DENSITY = 2.26e-4          # rad/s/sqrt(Hz), imu.yaml


def change_of(e):
    d = np.diff(e); return dict(rms_deg={k: round(float(np.sqrt(np.mean((e[k:] - e[:-k]) ** 2))), 4) for k in SPANS}, correlation=round(float(np.corrcoef(d[1:], d[:-1])[0, 1]), 3))


def about_vertical(R):
    return np.arctan2(R[:, 1, 0] - R[:, 0, 1], R[:, 0, 0] + R[:, 1, 1])


def main(path):
    g = np.random.default_rng(0); a, b = change_of(g.normal(0, 0.14, 200_000)), change_of(np.cumsum(g.normal(0, 0.10, 200_000)))
    K1 = dict(white=a, walk=b); K1["PASS"] = all(abs(a["rms_deg"][k] - 0.198) < 0.004 for k in SPANS) and abs(a["correlation"] + 0.5) < 0.02 and abs(b["rms_deg"][1] - 0.1) < 0.002 and abs(b["rms_deg"][10] - 0.316) < 0.01 and abs(b["correlation"]) < 0.02
    if not K1["PASS"]: raise SystemExit(f"the known answer failed: {K1}")

    page = next(Path("docs/26-state-estimation").glob("00-*.qmd")); plt.show = plt.close; names = globals(); path = str(Path(path).resolve())
    for cell in re.findall(r"^```\{python\}\n(.*?)^```", page.read_text(), re.S | re.M):
        if "_setup.py" in cell: continue
        exec(cell, names)                                       # its worker processes look the functions up in the main module
        if "both" in names: break
    t, omega, up, turned, both, C = (names[x] for x in ("t", "omega", "up", "turned", "both", "C")); sec = names["seconds"][names["inside"]]; truth = names["true_heading"][names["inside"]]
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); mount = SP.T_BASE_IMU[:3, :3]; psi = np.unwrap(about_vertical(T[:, :3, :3] @ mount))
    known = np.flatnonzero((t >= ts[0]) & (t <= ts[-1])); T_at = SP.interp(ts, T, t[known]); good = np.isfinite(T_at[:, 0, 0]); known = known[good]
    best = up.copy(); best[known] = (T_at[good][:, :3, :3] @ mount)[:, 2, :]                                   # the vertical in the sensor's axes
    apart = np.degrees(np.arccos(np.clip(np.sum(up * best, 1)[known], -1, 1))); e = np.array([0, 0, 1.0])
    late = np.clip(np.searchsorted(ts, sec), 1, len(ts) - 1); near = late - ((sec - ts[late - 1]) < (ts[late] - sec)); at = ts[near]

    def turn(u):
        s = np.r_[0, np.cumsum(np.sum((u + e) / (1 + u @ e)[:, None] * omega, 1)[:-1] * np.diff(t))]; return lambda when: np.interp(when, t, s)

    def steady(x):
        return np.degrees(x) - np.degrees(np.mean(np.diff(x))) * np.arange(len(x))

    res = dict(K1=K1, headings=len(sec), up_apart_median_deg=float(np.median(apart)), gap_between_poses_ms=[float(1000 * np.quantile(ts[late] - ts[late - 1], q)) for q in (0.05, 0.5, 0.95)], sensor_noise_over_1s_deg=float(np.degrees(DENSITY)))
    offsets = np.arange(-30, 31, 2) / 1000
    for name, u in (("accelerometer", up), ("reference", best)):
        g = turn(u); one = [np.std(np.diff(np.degrees(g(at + dt) - psi[near]))) for dt in offsets]; dt = float(offsets[int(np.argmin(one))])
        res[name] = dict(page=change_of(steady(g(sec) - truth)), at_poses=change_of(steady(g(at) - psi[near])), clock_ms=1000 * dt, at_poses_and_clock=change_of(steady(g(at + dt) - psi[near])))
    old = json.loads(Path("results/ch26/heading_changes.json").read_text())["real"]["rms_deg"]; now = change_of(both); res["K2"] = dict(record=old, here=now, PASS=all(abs(old[str(k)] - now["rms_deg"][k]) < 0.01 for k in SPANS))
    # K3: the miss of a straight line between two poses
    fine = np.arange(sec[0], sec[-1], 0.01); w = np.gradient(turned(fine), fine); a = np.degrees(np.gradient(w, fine)); f1, f2 = sec - ts[late - 1], ts[late] - sec
    byhand = float(np.sqrt(np.mean((f1 * f2 / 2) ** 2)) * np.sqrt(np.mean(a**2))); carried = np.degrees(psi[near] + turned(sec) - turned(at) - truth)
    res["K3"] = dict(rms_acceleration_deg_s2=float(np.sqrt(np.mean(a**2))), by_hand_deg=byhand, removed_deg=float(np.sqrt(np.mean(carried**2)))); res["K3"]["PASS"] = abs(byhand / res["K3"]["removed_deg"] - 1) < 0.2
    # N1: the test of Exercise 6, with the reference carried from its nearest pose to the second by the gyroscope
    i = np.flatnonzero(names["inside"])[1:]; D = both - carried; D = D - D[0]; score = lambda d: float(np.radians(d[1:]) @ np.linalg.solve(C[np.ix_(i, i)], np.radians(d[1:]))); z = np.linalg.solve(np.linalg.cholesky(C[np.ix_(i, i)]), np.radians(D[1:])) ** 2
    res["N1"] = dict(headings=len(i), page=score(both), at_poses=score(D), at_poses_without_5_largest=float(np.sort(z)[:-5].sum()), largest_at_s=[int(x) for x in (sec[1:] - names["start"])[np.argsort(-z)[:8]]], changes=change_of(D), rms_deg=[float(np.sqrt(np.mean(x**2))) for x in (both, D)])
    res["N1"]["PASS"] = abs(res["N1"]["at_poses"] - len(i)) <= 2 * (2 * len(i)) ** 0.5
    p = res["accelerometer"]; res["between_is_a_cause"] = p["at_poses"]["rms_deg"][1] < 2 / 3 * p["page"]["rms_deg"][1]; res["clock_is_a_cause"] = p["at_poses_and_clock"]["rms_deg"][1] < 2 / 3 * p["at_poses"]["rms_deg"][1]
    Path(path).write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
