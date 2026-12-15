"""Chapter 6 lab, part 1: what the raw Keble College 04 sweeps keep of the QT64's firing, checked against its manual.

    python -m labs.ch06.firing OUT_DIR [--smoke]

Reads every STEP-th raw sweep (sensor frame, no poses). The manual values are the design table of Appendix I of the
QT64 user manual, editions Q01-en-220410 and Q01-en-241210, which agree: 64 channels, channel 1 at the bottom
(-52.121 deg) to channel 64 at the top (+52.133 deg); horizontal resolution 0.6 deg at 10 Hz, so 600 firing rounds per
rotation, one every 166.67 us; within a round channel n fires at the offset dt(n) of the manual's firing-time table
(2.31 us for channel 1 to 136.45 us for channel 64). Both editions say dual return is first and last, the first return
in the odd block and the last in the even block of each pair.

Checks, written before running:
 F1 ring r of the PCD is channel r + 1: the median elevation atan2(z, hypot(x, y)) of each ring's returns beyond 1 m
    is within 0.3 deg of the design elevation of that channel, for all 64 rings. (First written for returns beyond 5 m;
    changed before any result, when the smoke run crashed because rings 0 to 10 of a hand-held sensor see only the
    ground within 5 m. The median beyond 5 m is still reported where a ring has such returns.)
 F2 the azimuth step between neighbouring firings of one ring has a median of 0.6 deg (within 0.005 deg) on every
    ring, and no ring holds more than 600 distinct azimuths in one sweep.
 F3 the timestamps carry the per-channel firing offsets: for every ring n, the median of t(n) - t(ring 0 of the same
    round) is within 1 us of dt(n + 1) - dt(1).
 F4 the echo order matches first-and-last: of the two echoes at one (ring, azimuth) whose ranges differ by more than
    10 cm, the one with the earlier timestamp (which would be the odd block if the driver stamps blocks in packet
    order) is the nearer in at least 99 % of pairs.
Reported: echoes per (ring, azimuth) slot; share of identical pairs; share of the 600 firings per ring and sweep with
no point at all, per ring (sky, absorbers, range limits, and anything the driver dropped); the time between the two
echoes of a pair; intensity of first against last in differing pairs.
SMOKE (--smoke): 5 sweeps spread over the sequence.

History of the smoke run. F3 first failed on ring 0 alone (1.43 us), a bug in the check: it looked for the latest
ring-0 time before t + 1 ns, and at 1.7e9 s a float64 timestamp has a resolution of 0.24 us, so t + 1 ns == t and ring 0
was compared with the previous round. Fixed with side="right". F1 FAILS (max 0.48 deg) and stays failed. Cause, tested
on 17 sweeps: each ring's median elevation is the same to 0.001 deg in every range band from 1-2 m to 20-60 m, so the
points carry one fixed elevation per ring and no origin offset. The differences from the design table are smooth in the
channel number (-0.48 deg at the bottom, +0.07 deg near the top), the signature of a per-unit angle table. The manual
says the design values differ from each unit's angle-correction file, and that file is not part of the dataset. The
0.3 deg tolerance was set without knowing how far a unit departs from the design.
"""
import json, sys
from pathlib import Path
import numpy as np
from recon3d.spires import Sweeps, seq_dir
from recon3d.pcd import xyz
from recon3d.runrec import RunRecord

ELEV = np.array([-52.121, -49.785, -47.577, -45.477, -43.465, -41.528, -39.653, -37.831, -36.055, -34.32, -32.619, -30.95,
                 -29.308, -27.69, -26.094, -24.517, -22.964, -21.42, -19.889, -18.372, -16.865, -15.368, -13.88, -12.399,
                 -10.925, -9.457, -7.994, -6.535, -5.079, -3.626, -2.175, -0.725, 0.725, 2.175, 3.626, 5.079, 6.534, 7.993,
                 9.456, 10.923, 12.397, 13.877, 15.365, 16.861, 18.368, 19.885, 21.415, 22.959, 24.524, 26.101, 27.697,
                 29.315, 30.957, 32.627, 34.328, 36.064, 37.84, 39.662, 41.537, 43.475, 45.487, 47.587, 49.795, 52.133])
DT = np.array([2.31, 4.37, 6.43, 8.49, 10.54, 12.60, 14.66, 16.71, 19.16, 21.22, 23.28, 25.34, 27.39, 29.45, 31.50, 33.56,
               36.61, 38.67, 40.73, 42.78, 44.84, 46.90, 48.95, 51.01, 53.45, 55.52, 57.58, 59.63, 61.69, 63.74, 65.80, 67.86,
               70.90, 72.97, 75.02, 77.08, 79.14, 81.19, 83.25, 85.30, 87.75, 89.82, 91.87, 93.93, 95.98, 98.04, 100.10,
               102.15, 105.20, 107.26, 109.32, 111.38, 113.43, 115.49, 117.54, 119.60, 122.05, 124.11, 126.17, 128.22,
               130.28, 132.34, 134.39, 136.45])
assert len(ELEV) == 64 and len(DT) == 64


def slots(a):
    """Group one sweep's returns into (ring, azimuth) slots. Returns ring, az (deg), r, t (s), intensity, slot id."""
    p = xyz(a); ring = a["ring"].astype(np.int64); r = np.linalg.norm(p, axis=1)
    az = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360; t = a["timestamp"].astype(np.float64)
    ok = np.isfinite(r) & (r > 0)
    ring, az, r, t, it, p = ring[ok], az[ok], r[ok], t[ok], a["intensity"][ok].astype(np.float64), p[ok]
    o = np.lexsort((az, ring)); ring, az, r, t, it, p = ring[o], az[o], r[o], t[o], it[o], p[o]
    new = np.r_[True, (ring[1:] != ring[:-1]) | (np.diff(az) > 0.05)]
    return ring, az, r, t, it, p, np.cumsum(new) - 1


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); S = Sweeps("kb04")
    idx = np.linspace(0, len(S) - 1, 5).astype(int) if smoke else np.arange(0, len(S), 20)
    with RunRecord(out, dict(sweeps=idx.tolist(), smoke=smoke), [seq_dir("kb04") / "raw/lidar-clouds.zip"]) as rec:
        el = [[] for _ in range(64)]; el5 = [[] for _ in range(64)]; steps = [[] for _ in range(64)]; maxaz = np.zeros(64, int); tdiff = [[] for _ in range(64)]
        empty = np.zeros((len(idx), 64)); per_slot = np.zeros(4, np.int64); pairs = dict(n=0, eq=0, diff10=0, first_nearer=0, dt=[], it_first=[], it_last=[], dr=[])
        for k, i in enumerate(idx):
            ring, az, r, t, it, p, sid = slots(S[i])
            assert ring.min() >= 0 and ring.max() <= 63, (ring.min(), ring.max())
            cnt = np.bincount(sid); per_slot += np.bincount(np.minimum(cnt, 3), minlength=4)
            first = np.r_[True, sid[1:] != sid[:-1]]                                       # one entry per slot
            e_ = np.degrees(np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1])))
            for n in range(64):
                m = ring == n
                el[n].append(e_[m & (r > 1)]); el5[n].append(e_[m & (r > 5)])
                a_ = az[m & first]; maxaz[n] = max(maxaz[n], len(a_)); empty[k, n] = 1 - len(a_) / 600
                if len(a_) > 1:
                    steps[n].append(np.diff(a_))
            # pairs: slots with exactly two echoes
            two = np.nonzero(cnt == 2)[0]; start = np.searchsorted(sid, two)
            a0, a1 = start, start + 1; e = t[a0] <= t[a1]; ea, la = np.where(e, a0, a1), np.where(e, a1, a0)
            pairs["n"] += len(two); pairs["eq"] += int((np.abs(r[ea] - r[la]) < 1e-4).sum())
            d = np.abs(r[ea] - r[la]) > 0.10; pairs["diff10"] += int(d.sum()); pairs["first_nearer"] += int((r[ea][d] < r[la][d]).sum())
            pairs["dt"].append((t[la] - t[ea]) * 1e6); pairs["it_first"].append(it[ea][d]); pairs["it_last"].append(it[la][d]); pairs["dr"].append((r[la] - r[ea])[d])
            # F3: per ring, time since the latest ring-0 return at or before it (earlier echo of each slot only)
            st = np.nonzero(first)[0]; ts, rs = np.minimum.reduceat(t, st), ring[st]          # the earlier echo of each slot
            t0 = np.sort(ts[rs == 0])
            for n in range(64):
                tn = ts[rs == n]; j = np.searchsorted(t0, tn, side="right") - 1; ok = j >= 0
                dd = (tn[ok] - t0[j[ok]]) * 1e6; tdiff[n].append(dd[dd < 160])
        elev = np.array([np.median(np.concatenate(e)) for e in el])
        elev5 = np.array([np.median(np.concatenate(e)) if sum(len(x) for x in e) >= 100 else np.nan for e in el5]); step = np.array([np.median(np.concatenate(s)) for s in steps])
        tmed = np.array([np.median(np.concatenate(d)) if sum(len(x) for x in d) else np.nan for d in tdiff])
        F1 = dict(max_abs_diff_deg=float(np.abs(elev - ELEV).max()), PASS=bool(np.abs(elev - ELEV).max() < 0.3))
        F2 = dict(step_min=float(step.min()), step_max=float(step.max()), max_azimuths=int(maxaz.max()),
                  PASS=bool(np.all(np.abs(step - 0.6) < 0.005) and maxaz.max() <= 600))
        pred = DT - DT[0]; F3 = dict(max_abs_diff_us=float(np.nanmax(np.abs(tmed - pred))), PASS=bool(np.all(np.abs(tmed - pred) < 1)))
        share = pairs["first_nearer"] / max(pairs["diff10"], 1)
        F4 = dict(pairs_differing=pairs["diff10"], share_earlier_nearer=share, PASS=bool(pairs["diff10"] > 0 and share >= 0.99))
        dt = np.concatenate(pairs["dt"]); itf, itl = np.concatenate(pairs["it_first"]), np.concatenate(pairs["it_last"]); dr = np.concatenate(pairs["dr"])
        res = dict(sweeps=len(idx), echoes_per_slot_0_1_2_3plus=per_slot.tolist(), pairs=pairs["n"], share_pairs_identical=pairs["eq"] / max(pairs["n"], 1),
                   share_pairs_differ_10cm=pairs["diff10"] / max(pairs["n"], 1), pair_dt_us=dict(p1=float(np.percentile(dt, 1)), p50=float(np.median(dt)), p99=float(np.percentile(dt, 99))),
                   differing=dict(dr_p50_m=float(np.median(dr)), dr_p90_m=float(np.percentile(dr, 90)), share_first_brighter=float((itf > itl).mean()),
                                  intensity_first_p50=float(np.median(itf)), intensity_last_p50=float(np.median(itl))),
                   rings=dict(elev_deg=elev.tolist(), elev_beyond5m_deg=[None if np.isnan(v) else v for v in elev5.tolist()], elev_design_deg=ELEV.tolist(), step_deg=step.tolist(), dt_us=tmed.tolist(), dt_manual_us=pred.tolist(),
                              empty_share_mean=empty.mean(0).tolist()),
                   F1=F1, F2=F2, F3=F3, F4=F4)
        res["PASS"] = bool(F1["PASS"] and F2["PASS"] and F3["PASS"] and F4["PASS"]); rec.extra["PASS"] = res["PASS"]
        (out / "firing.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rings"}, indent=1))
    print("elev - design:", np.round(elev - ELEV, 3).tolist()); print("dt - manual:", np.round(tmed - pred, 2).tolist())
    print("empty share by ring:", np.round(empty.mean(0), 3).tolist())


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
