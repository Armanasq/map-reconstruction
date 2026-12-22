"""Test for the byte accounting of the PCD reader (Chapters 2 and 11), on files built with a known layout.

    python -m pytest tests            or            python tests/test_ch11.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recon3d.pcd import read_pcd                                         # noqa: E402

HEAD = (b"VERSION 0.7\nFIELDS x y z _ intensity _ timestamp ring _\nSIZE 4 4 4 1 4 1 8 2 1\nTYPE F F F U F U F U U\n"
        b"COUNT 1 1 1 4 1 4 1 1 14\nWIDTH 3\nHEIGHT 1\nPOINTS 3\nDATA binary\n")


def records():
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("_a", "u1", (4,)), ("intensity", "<f4"), ("_b", "u1", (4,)),
                   ("timestamp", "<f8"), ("ring", "<u2"), ("_c", "u1", (14,))])
    a = np.zeros(3, dt); a["x"] = [1, 2, 3]; a["timestamp"] = 1.71e9 + np.arange(3) * 1e-6; a["ring"] = [0, 31, 63]
    return a


def test_48_byte_records_and_4096_byte_header_block():
    a = records(); assert a.dtype.itemsize == 48
    b = read_pcd(HEAD + a.tobytes() + bytes(4096 - len(HEAD)))          # zero tail: header + tail = 4,096 B, as in Spires
    assert np.array_equal(b["x"], [1, 2, 3]) and np.array_equal(b["ring"], [0, 31, 63]) and np.array_equal(b["timestamp"], a["timestamp"])


def test_a_missing_byte_or_stray_tail_fails():
    a = records().tobytes()
    for buf in (HEAD + a[:-1], HEAD + a + b"\x01"):
        try:
            read_pcd(buf)
        except ValueError:
            continue
        raise AssertionError("byte accounting did not fail")


def test_a_header_without_its_fields_is_refused_with_a_reason():
    for line in (b"FIELDS x y z _ intensity _ timestamp ring _\n", b"POINTS 3\n"):
        try:
            read_pcd(HEAD.replace(line, b"") + records().tobytes())
        except ValueError as e:
            assert "lacks" in str(e); continue
        raise AssertionError("a header without " + line.split()[0].decode() + " was accepted")


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn(); print("ok", k)
