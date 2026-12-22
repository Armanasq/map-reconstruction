"""Chapter 11 lab: a data survey of every raw LiDAR sweep of Keble College 04.

    python -m labs.ch11.survey OUT_DIR [--smoke]

Each sweep is read from raw/lidar-clouds.zip with recon3d.pcd, which asserts byte accounting. Returns are grouped into
firing slots (ring, azimuth to 0.05 deg), as in Chapter 6. The firing grid is 64 rings x 600 azimuths, 0.6 deg apart
(Chapter 6, F2); a slot of the grid with no return is "inferred empty".

Checks, written before running:
 B1 (bytes) every sweep in the zip is read, and its size is header + POINTS x 48 B + zero padding to a multiple of
    4,096 B (asserted by the reader), with no NaN coordinate and no zero range.
 T1 (sweep time) the time in each file name equals the earliest point time within 1 us. The dataset paper, Section
    5.1.2: "the timestamp is the start time for each sweep".
 T2 (point times) every point lies within 0.1002 s after its file's time.
 T3 (sweep spacing) consecutive file times are 0.1 s apart within 1 ms, apart from counted gaps.
 R1 (Chapter 6 on every sweep) Chapter 6 sampled every 20th sweep and published 24.38 % of grid slots empty and 95.73 %
    of two-echo slots identical. The whole sequence must give both within 0.5 percentage points.
Reported: the five slot states of the outline for the whole sequence, the share of grid slots without a return by
ring and 3 deg azimuth sector (occupancy.npy), and the range distribution below 1.5 m, to judge whether empty slots
come from a range filter.
History. The smoke run failed T2: 19 of 50 sweeps spanned more than 0.1002 s, up to 0.10084 s. labs/ch11/diag_t2.py
tested the first hypothesis, that a sweep holds more than one revolution: it does not, no late slot repeats an
azimuth of the same sweep's start or the next sweep's start. Every sweep starts at azimuth 82.05 deg (82.29 once):
sweeps are cut by angle. On all 50 sweeps the span equals the interval to the next sweep's start plus 0.21 to 0.30 ms,
the last firing block and its second echo, and those intervals vary from 97.7 to 100.6 ms. The revolution period
varies; T2 assumed it never exceeds 0.1 s. T2 stays as written.
The first occupancy map binned raw azimuths into 3 deg sectors and showed a dotted row on rings 34 and 35, whose
firings sit at the 0.6 deg grid's bin edges; slots are now binned by firing column, each ring's phase removed.
T3's PASS was always written as true, whatever the spacings (found 22 Dec 2026), and the published record says so. spacing()
now applies its text: every interval is a whole number of 0.1 s steps to within 1 ms. The full run's record has 710
intervals of 96 to 102 ms, so T3 fails, for T2's reason: the sweeps are cut by angle and the revolution period varies.
No sweep is missing. labs/ch11/diag_t3.py measures the spacing again from the file names. B1's text is
wrong in one word: header plus padding, not the whole file, is a multiple of 4,096 B (4,096 exactly), as recon3d.pcd checks.
Writes survey.json and occupancy.npy. SMOKE (--smoke): 50 sweeps spread over the sequence.
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from recon3d.pcd import xyz
from recon3d.spires import Sweeps, seq_dir
from recon3d.runrec import RunRecord

S = None


def init():
    global S
    S = Sweeps("kb04")


def spacing(t):
    """Check T3 on the sweeps' file times (s, in order). An interval that is not one 0.1 s step within 1 ms is listed; T3
    passes if each of those is a counted gap, a larger whole number of steps within 1 ms."""
    d = np.diff(t); off = d[np.abs(d - 0.1) > 1e-3]; steps = np.round(off / 0.1)
    return dict(off_spacing=len(off), spacings=sorted(set(np.round(off, 3).tolist())), missing_sweeps=int(steps.sum() - len(off)),
                PASS=bool(np.all((steps > 1) & (np.abs(off - 0.1 * steps) <= 1e-3))))


def one(i):
    info = S.z.getinfo(S.names[i]); a = S[i]; n = len(a)
    p = xyz(a); r = np.linalg.norm(p, axis=1); t = a["timestamp"].astype(np.float64); ring = a["ring"].astype(np.int64)
    bad = int((~np.isfinite(p).all(1)).sum()); zero = int((r == 0).sum())
    az = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360
    o = np.lexsort((az, ring)); rs, az_, r_ = ring[o], az[o], r[o]
    new = np.r_[True, (rs[1:] != rs[:-1]) | (np.diff(az_) > 0.05)]; sid = np.cumsum(new) - 1; cnt = np.bincount(sid)
    st = np.nonzero(new)[0]; two = st[cnt == 2]
    # firing column of each slot: remove each ring's azimuth phase on the 0.6 deg grid (circular mean), then round
    ang = np.exp(2j * np.pi * az_[st] / 0.6); z = np.zeros(64, complex); np.add.at(z, rs[st], ang); ph = (np.angle(z) / (2 * np.pi) * 0.6) % 0.6
    k = np.round((az_[st] - ph[rs[st]]) / 0.6).astype(int) % 600
    occ = np.zeros((64, 120)); np.add.at(occ, (rs[st], k // 5), 1)
    return dict(i=i, bytes=info.file_size, n=n, bad=bad, zero=zero, t_name=float(S.t[i]), t_min=float(t.min()), t_max=float(t.max()),
                slots=len(cnt), echo_hist=np.bincount(np.minimum(cnt, 3), minlength=4).tolist(),
                pairs=len(two), pairs_same=int((np.abs(r_[two] - r_[two + 1]) < 1e-4).sum()), occ=occ,
                near=np.histogram(r, bins=np.arange(0, 1.51, 0.05))[0], rmin=float(r.min()))


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); init(); N = len(S)
    idx = np.linspace(0, N - 1, 50).astype(int) if smoke else np.arange(N)
    with RunRecord(out, dict(smoke=smoke, sweeps=len(idx)), [seq_dir("kb04") / "raw/lidar-clouds.zip"]) as rec:
        with Pool(16, initializer=init) as pool:
            R = pool.map(one, idx.tolist(), chunksize=16)
        n = np.array([x["n"] for x in R]); slots = np.array([x["slots"] for x in R]); tn = np.array([x["t_name"] for x in R])
        dt_start = np.array([x["t_min"] - x["t_name"] for x in R]); span = np.array([x["t_max"] - x["t_name"] for x in R])
        hist = np.sum([x["echo_hist"] for x in R], 0); pairs = sum(x["pairs"] for x in R); same = sum(x["pairs_same"] for x in R)
        grid = 64 * 600 * len(R); empty = 1 - slots.sum() / grid
        occ = 1 - np.sum([x["occ"] for x in R], 0) / (5 * len(R))
        B1 = dict(sweeps=len(R), in_zip=N, bad_xyz=int(sum(x["bad"] for x in R)), zero_range=int(sum(x["zero"] for x in R)),
                  non_data_bytes=sorted({x["bytes"] - 48 * x["n"] for x in R}), sizes_multiple_of_4096=bool(all(x["bytes"] % 4096 == 0 for x in R)), PASS=True)
        B1["PASS"] = bool(B1["bad_xyz"] == 0 and B1["zero_range"] == 0 and (smoke or len(R) == N))
        T1 = dict(max_abs_us=float(np.abs(dt_start).max() * 1e6), PASS=bool(np.abs(dt_start).max() < 1e-6))
        T2 = dict(max_span_s=float(span.max()), min_offset_s=float(dt_start.min()), PASS=bool(span.max() <= 0.1002 and dt_start.min() >= -1e-6))
        res = dict(points=int(n.sum()), points_per_sweep=dict(min=int(n.min()), p50=float(np.median(n)), max=int(n.max())), echoes_per_slot_0_1_2_3plus=hist.tolist(),
                   empty_share=float(empty), pairs=int(pairs), share_pairs_identical=same / max(pairs, 1), B1=B1, T1=T1, T2=T2)
        if not smoke:
            res["T3"] = spacing(tn)
            res["R1"] = dict(empty_share=float(empty), chapter6=0.24376, identical=same / pairs, chapter6_identical=0.95731,
                             PASS=bool(abs(empty - 0.24376) <= 0.005 and abs(same / pairs - 0.95731) <= 0.005))
        near = np.sum([x["near"] for x in R], 0)
        res["range_below_1_5m"] = dict(bin_m=0.05, counts=near.tolist(), min_range_m=float(min(x["rmin"] for x in R)))
        res["states"] = dict(recorded_slots=int(slots.sum()), recorded_no_echo="not observable without the packets", inferred_empty_slots=int(grid - slots.sum()),
                             missing_sweeps=res.get("T3", {}).get("missing_sweeps"), invalid_records=B1["bad_xyz"] + B1["zero_range"])
        checks = ("B1", "T1", "T2") + (() if smoke else ("T3", "R1"))
        res["PASS"] = all(res[c]["PASS"] for c in checks); rec.extra["PASS"] = res["PASS"]
        np.save(out / "occupancy.npy", occ.astype(np.float32)); (out / "survey.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "range_below_1_5m"}, indent=1)); print(res["range_below_1_5m"])


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
