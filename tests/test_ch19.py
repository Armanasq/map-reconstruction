import numpy as np
from labs.ch19.export import second_echo_mask
from recon3d.spires import dual_duplicate_mask


def pts(rows):
    """rows of (ring, azimuth in degrees, range, timestamp)"""
    a = np.zeros(len(rows), [("x", "f4"), ("y", "f4"), ("z", "f4"), ("ring", "u2"), ("timestamp", "f8")])
    for i, (ring, az, r, t) in enumerate(rows):
        a[i] = (r * np.cos(np.radians(az)), r * np.sin(np.radians(az)), 0.0, ring, t)
    return a


def test_echo_flags_hand():
    """An identical pair, a differing pair stamped in reverse order, and two single echoes. The later-stamped point of
    each pair is the second echo; only the identical pair has a copy, and the copy is one of its two points."""
    a = pts([(0, 10.0, 5.0, 0.0), (0, 10.0, 5.0, 166.65e-6),
             (2, 10.0, 7.0, 166.65e-6), (2, 10.0, 4.0, 0.0),
             (1, 10.0, 5.0, 0.0), (0, 20.0, 5.0, 0.0)])
    assert second_echo_mask(a).tolist() == [False, True, True, False, False, False]
    dup = dual_duplicate_mask(a)
    assert dup.sum() == 1 and dup[:2].sum() == 1
