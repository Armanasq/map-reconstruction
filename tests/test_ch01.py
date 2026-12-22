"""Known-answer tests for the Chapter 1 code. No dataset needed.

    python -m pytest tests            or            python tests/test_ch01.py

Every expected value comes from a hand calculation or from byte counting, not from an earlier run of the same code.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recon3d import spires as S                                   # noqa: E402
from recon3d.pcd import read_pcd, xyz                              # noqa: E402
from labs.ch01 import chart, facade, fig_data                   # noqa: E402


def _pcd(n, extra=b""):
    """A binary PCD with a COUNT 3 field, the case a reader that ignores COUNT gets wrong without an error."""
    head = (b"VERSION .7\nFIELDS x y z normal ring\nSIZE 4 4 4 4 2\nTYPE F F F F U\nCOUNT 1 1 1 3 1\n"
            b"WIDTH %d\nHEIGHT 1\nPOINTS %d\nDATA binary\n" % (n, n))
    dt = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("normal", "f4", (3,)), ("ring", "u2")])
    rec = np.zeros(n, dt); rec["x"] = np.arange(n); rec["y"] = 10 + np.arange(n); rec["z"] = -1
    rec["normal"] = [0, 0, 1]; rec["ring"] = np.arange(n) % 64
    return head + rec.tobytes() + extra, head


def test_pcd_count_and_bytes():
    buf, head = _pcd(5)
    assert len(buf) == len(head) + 5 * (4 * 3 + 4 * 3 + 2)              # 26 B per record, by hand
    a = read_pcd(buf)
    assert a.dtype.itemsize == 26 and a["normal"].shape == (5, 3)
    assert np.array_equal(xyz(a)[:, 1], 10 + np.arange(5)) and np.array_equal(a["ring"], np.arange(5))


def test_pcd_rejects_wrong_byte_count():
    buf, _ = _pcd(5)
    for bad in (buf[:-1], buf + b"\x01\x02"):                        # one byte short; non-zero surplus
        try:
            read_pcd(bad)
        except ValueError:
            continue
        raise AssertionError("a PCD with the wrong number of data bytes was accepted")


def test_interp_halfway():
    # pose 0: identity at t = 0; pose 1: 90 deg about z and 2 m along x at t = 1. Halfway: 45 deg and 1 m.
    T = np.tile(np.eye(4), (2, 1, 1)); T[1, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]; T[1, 0, 3] = 2
    G = S.interp(np.array([0.0, 1.0]), T, [0.5], max_gap=2)[0]
    c = np.sqrt(0.5)
    assert np.allclose(G[:3, :3], [[c, -c, 0], [c, c, 0], [0, 0, 1]]) and np.allclose(G[:3, 3], [1, 0, 0])
    assert np.isnan(S.interp(np.array([0.0, 1.0]), T, [1.5], max_gap=2)[0, 0, 0])   # outside the trajectory


def _sweep(t):
    dt = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("timestamp", "f8"), ("ring", "u2")])
    a = np.zeros(len(t), dt); a["x"] = 10; a["timestamp"] = t; a["ring"] = 1
    return a


def test_deskew_moving_sensor():
    # Sensor moving at 1.2 m/s along x, no rotation, T_bl = identity. A return 10 m ahead fired at time t lands at
    # x = 10 + 1.2 t. With one pose (the median time, 0.05 s) every return lands at 10.06.
    ts = np.arange(21) * 0.05; T = np.tile(np.eye(4), (21, 1, 1)); T[:, 0, 3] = 1.2 * ts   # 20 Hz, as the reference
    t = np.array([0.0, 0.05, 0.1])
    d = S.deskew(_sweep(t), ts, T, T_bl=np.eye(4))
    s = S.deskew(_sweep(t), ts, T, T_bl=np.eye(4), single_pose=True)
    assert np.allclose(d["p"][:, 0], 10 + 1.2 * t, atol=1e-6) and np.allclose(s["p"][:, 0], 10.06, atol=1e-6)
    assert np.allclose(d["o"][:, 0], 1.2 * t, atol=1e-9)


def test_dual_duplicates():
    a = np.zeros(3, np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("ring", "u2")]))
    a["x"] = [5.0, 5.0, 7.0]; a["ring"] = 3            # 0 and 1: same ring, azimuth and range; 2: a second, longer echo
    assert S.dual_duplicate_mask(a).tolist() == [False, True, False]


def test_occupancy_one_ray():
    # One ray along x from 0.05 to 1.05 m through 10 cm cells. The end cell gets +0.85. Free updates stop one cell
    # (v / rho = 10 %) before the end, so cells 0 to 9 get -0.4 once each, and nothing else changes.
    o = np.array([[0.05, 0.05, 0.05]]); p = np.array([[1.05, 0.05, 0.05]])
    L = facade.occupancy(o, p, lo=np.zeros(3), hi=np.array([2.0, 1.0, 1.0]), v=0.1)
    want = np.zeros_like(L); want[:10, 0, 0] = -0.4; want[10, 0, 0] = 0.85
    assert np.allclose(L, want)


def test_tsdf_plane_known_answer():
    r = facade.synthetic_check()
    assert r["median_abs_b_mm"] <= 5.0 and r["front_value"] > 0 and r["n_vertices"] > 1000


def test_projection_by_hand():
    # Camera at the origin looking along +y, 36 mm lens on a 36 mm sensor: focal length = image width in pixels.
    # A point 1 m ahead and 0.1 m to the right lands 0.1 W right of centre; 0.1 m up lands 0.1 W above centre.
    W, H = 1000, 600; cam = dict(loc=[0, 0, 0], target=[0, 1, 0], lens=36.0)
    assert np.allclose(fig_data.project([0.1, 1, 0], W=W, H=H, **cam), [600, 300])
    assert np.allclose(fig_data.project([0, 1, 0.1], W=W, H=H, **cam), [500, 200])


def test_colour_ramp():
    assert chart.SEQ_BLUE == fig_data.SEQ_BLUE                        # key and images use the same ramp
    rgb = fig_data.ramp(np.array([0.0, 0.2, 0.5, np.inf]))
    assert rgb[0].tolist() == [0x9d, 0xc8, 0xf7] and rgb[1].tolist() == rgb[2].tolist() == [0x0e, 0x3d, 0x7e]
    assert rgb[3].tolist() == list(fig_data.NO_SURVEY)


def test_interp_at_a_stored_pose_behind_a_gap():
    # Poses at 0, 0.1, 1.0 and 1.1 s. The one at 1.0 s is stored, so nothing has to be interpolated over the 0.9 s before it.
    ts = np.array([0.0, 0.1, 1.0, 1.1]); T = np.tile(np.eye(4), (4, 1, 1)); T[:, 0, 3] = [0, 1, 2, 3]
    seen = lambda **k: np.isfinite(S.interp(ts, T, [0.1, 0.5, 1.0, 1.05], **k)[:, 0, 3]).tolist()
    assert seen() == [True, False, False, True]                          # the published behaviour
    assert seen(keep_exact=True) == [True, False, True, True]
    assert np.allclose(S.interp(ts, T, [1.0], keep_exact=True)[0], T[2], atol=1e-12)
    assert np.isfinite(S.interp(ts[1:], T[1:], [0.1], keep_exact=True)).all()    # the first pose, with the gap behind it


def test_tum_refuses_times_that_do_not_increase(tmp_path):
    f = tmp_path / "t.txt"; f.write_text("0.0 0 0 0 0 0 0 1\n0.2 1 0 0 0 0 0 1\n"); assert len(S.tum(f)[0]) == 2
    for bad in ("0.2 0 0 0 0 0 0 1\n0.1 1 0 0 0 0 0 1\n", "0.1 0 0 0 0 0 0 1\n0.1 1 0 0 0 0 0 1\n"):
        f.write_text(bad)
        try:
            S.tum(f)
        except ValueError:
            continue
        raise AssertionError("an unsorted trajectory was accepted")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and not f.__code__.co_argcount]   # the rest need pytest
    for n, f in tests:
        f(); print("PASS", n)
    print(f"{len(tests)} passed")
