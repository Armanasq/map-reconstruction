import numpy as np
from scipy import stats

import labs.ch22.firing_model as Z
import recon3d.firing as F

RAYS = np.full(4, 0.25)


def scene(r, e, b, t, c=None, w=None, **more):
    n = len(r)
    return dict(r=np.array(r, float), e=np.array(e, float), b=np.array(b, float), t=np.array(t, float),
                c=np.ones(n) if c is None else np.array(c), w=np.ones((n, 4)) if w is None else np.array(w, float), a=RAYS, **more)


def test_firings_on_a_made_up_sweep():
    """Ring 5 with firings at 90.0 and 90.6 degrees: two echoes at 4 and 9 m, then the same echo stored twice."""
    turn = np.radians([90.0, 90.0, 90.6, 90.6]); r = np.array([9.0, 4.0, 7.0, 7.0])
    a = np.zeros(4, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("intensity", "f4"), ("ring", "u2"), ("timestamp", "f8")])
    a["x"], a["y"], a["ring"], a["intensity"] = r * np.cos(turn), r * np.sin(turn), 5, [10, 20, 30, 30]
    near, far, ni, fi = F.firings(a)
    assert np.isfinite(near).sum() == 2 and np.all(np.flatnonzero(np.isfinite(near[5])) == [150, 151])
    assert np.allclose([near[5, 150], far[5, 150], near[5, 151], far[5, 151]], [4, 9, 7, 7])
    assert (ni[5, 150], fi[5, 150], ni[5, 151]) == (20, 10, 30)


def test_flanked_needs_two_agreeing_neighbours_on_each_side():
    near = np.full((64, 600), 5.0); near[3, 101:] = 8.0; near[3, 100] = 6.0; light = near * 10
    before, after, ib, ia = F.flanked(near, near, light)
    assert (before[3, 100], after[3, 100], ib[3, 100], ia[3, 100]) == (5, 8, 50, 80)
    assert np.isnan(before[3, 99]) and np.isnan(before[3, 101])


def test_signals_by_hand():
    """A pane that lets 90 % through covers half of the beam in front of a wall: the wall gets 0.5 + 0.5 * 0.81 of its light."""
    s = scene([4, 5], [1, 1], [0.1, 0.5], [0.9, 0], w=[[1, 1, 0, 0], [1, 1, 1, 1]])
    index, S = F.signals(s, (True, True))
    assert list(index) == [0, 1] and np.allclose(S, [0.1 / 16 * 0.5, 0.5 / 25 * 0.905], rtol=1e-14)
    assert np.allclose(F.signals(s, (False, True))[1], [0.5 / 25], rtol=1e-14)


def test_detected():
    assert np.allclose(F.detected(np.array([1e-4, 1e-4 * np.exp(0.5), 0.0])), [0.5, stats.norm.cdf(1), 0], atol=1e-12)


def test_two_equal_pulses_split_at_two_sigma():
    for gap in (0.1, 0.6, 0.99):
        assert np.allclose(F.echoes([4, 4 + gap], [1, 1]), [4 + gap / 2], atol=1e-9)
    assert len(F.echoes([4, 5.01], [1, 1])) == 2 and len(F.echoes([4, 30], [1, 1e-3])) == 2
    assert 4.4 < F.echoes([4, 4.8], [1, 3])[0] < 4.8


def test_events_of_one_element_by_hand():
    P = F.events(scene([5], [0.6], [0.02], [0]))
    assert np.allclose(P, [1 - 0.6 * F.detected(8e-4), 0.6 * F.detected(8e-4), 0], atol=1e-14)


def test_events_equal_the_labs_with_object_and_clutter():
    """The lab writes the same model with other code (Newton's method for the maxima). Its pulse is 0.155 m."""
    rng = np.random.default_rng(4); done = 0
    while done < 4:
        s = Z.random_firing(rng)
        if len(s["r"]) > 1:
            continue
        P = F.events(s, pulse=Z.SP); done += 1
        assert np.allclose(P, Z.exact(s)[0], atol=1e-12) and abs(P.sum() - 1) < 1e-12


def test_events_equal_the_labs_with_three_elements():
    rng = np.random.default_rng(5)
    for _ in range(40):
        s = dict(Z.random_firing(rng), pf=0.0, pc=0.0)
        assert np.allclose(F.events(s, pulse=Z.SP), Z.exact(s)[0], atol=1e-12)


def test_playing_firings_agrees_with_the_sum():
    rng = np.random.default_rng(6)
    hedge = scene([8, 8.4, 8.8], [0.8] * 3, [0.02] * 3, [0.5] * 3, w=[[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]])
    fence = scene([8, 9.5], [0.6, 1], [0.02, 0.03], [0, 0], w=[[1, 1, 0, 0], [1, 1, 1, 1]])
    for s in (hedge, fence):
        P, count = F.events(s), F.sample(s, 40_000, rng); k = P * 40_000 > 5
        assert stats.chisquare(count[k], P[k] / P[k].sum() * count[k].sum()).pvalue > 1e-3
