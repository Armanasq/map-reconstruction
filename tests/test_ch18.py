import numpy as np
from labs.ch18.fusion import updates


def test_updates_hand():
    """A return 1.012 m along x: the segment 0.862-1.162 m crosses cells 17-23 (centres 0.875-1.175 m). The distance
    at a centre c is 1.012 - c; the last cell, -0.163 m, is beyond -15 cm and is not updated."""
    o, p = np.array([[0.0, 0.025, 0.025]]), np.array([[1.012, 0.025, 0.025]])
    want = 1.012 - (np.arange(17, 23) + 0.5) * 0.05
    for kind in ("euclid", "proj"):
        k, d, r = updates(o, p, kind)
        s = np.argsort(k[:, 0])
        assert k[s, 0].tolist() == list(range(17, 23)) and set(k[:, 1]) == {0} and set(k[:, 2]) == {0}
        assert np.allclose(d[s], want, atol=1e-12)


def test_updates_off_axis():
    """Off the ray the two distances differ: euclid is the straight-line distance to the end point, proj the distance
    along the ray, so on every cell both update, |euclid| >= |proj|, with the same sign."""
    o, p = np.array([[0.0, 0.0, 0.0]]), np.array([[2.013, 1.007, 0.31]])
    ke, de, _ = updates(o, p, "euclid"); kp, dp, _ = updates(o, p, "proj")
    E = {tuple(k): d for k, d in zip(ke.tolist(), de)}; P = {tuple(k): d for k, d in zip(kp.tolist(), dp)}
    common = set(E) & set(P)
    assert len(common) >= 6 and set(E) <= set(P)
    assert all(abs(E[k]) >= abs(P[k]) - 1e-12 and np.sign(E[k]) == np.sign(P[k]) for k in common)
