"""Tests for the slot grouping of Chapter 6 on a synthetic sweep laid out as the QT64 manual describes it.

    python -m pytest tests            or            python tests/test_ch06.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labs.ch06.firing import ELEV, DT, slots                         # noqa: E402

DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"), ("timestamp", "<f8"), ("ring", "<u2")])


def sweep(rng, drop=0.1, differ=0.05):
    """600 firing rounds x 64 channels, two echoes each: first, then last 166.67 us later in time (as the driver stamps
    them). A share `differ` of the last echoes lie 0.5 to 10 m behind the first; a share `drop` of slots are empty."""
    rows = []
    for c in range(600):
        t0 = 1.7e9 + c * 166.67e-6
        for n in range(64):
            if rng.random() < drop:
                continue
            az = np.radians(c * 0.6 + 0.3); el = np.radians(ELEV[n]); r1 = rng.uniform(2, 30)
            r2 = r1 + (rng.uniform(0.5, 10) if rng.random() < differ else 0)
            for r, dt in ((r1, 0), (r2, 166.67e-6)):
                rows.append((r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el), 10, t0 + DT[n] * 1e-6 + dt, n))
    a = np.array(rows, DTYPE); return a[rng.permutation(len(a))]


def test_slots_pairs_and_elevations():
    rng = np.random.default_rng(6); a = sweep(rng)
    ring, az, r, t, it, p, sid = slots(a)
    cnt = np.bincount(sid)
    assert (cnt == 2).all() and len(cnt) == len(a) // 2
    el = np.degrees(np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1])))
    assert np.abs(el - ELEV[ring]).max() < 1e-4                      # float32 coordinates
    st = np.searchsorted(sid, np.arange(len(cnt))); e = np.where(t[st] <= t[st + 1], st, st + 1); l_ = np.where(t[st] <= t[st + 1], st + 1, st)
    assert (r[e] <= r[l_] + 1e-4).all()                              # the earlier echo is never the farther


def test_no_more_than_600_azimuths():
    rng = np.random.default_rng(7); a = sweep(rng, drop=0.0)
    ring, az, *_, sid = slots(a)
    first = np.r_[True, sid[1:] != sid[:-1]]
    assert all((first & (ring == n)).sum() == 600 for n in range(64))


def test_how_low_median_centring_and_the_mad_read():
    """The factors the docstring of labs.ch06.noise gives for its estimator, from Gaussian noise sent through it."""
    from labs.ch06.noise import robust_sd
    rng = np.random.default_rng(6)
    for m, factor in ((10, 0.87), (15, 0.92), (20, 0.94), (50, 0.98)):
        x = rng.normal(size=(200_000 // m, m)); assert abs(robust_sd((x - np.median(x, 1, keepdims=True)).ravel()) - factor) < 0.015


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn(); print("ok", k)
