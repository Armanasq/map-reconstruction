import numpy as np
import labs.ch22.firing_model as Z


def test_two_equal_pulses_merge_at_two_sigma():
    for d in (0.0, 0.1, 0.3, 1.9 * Z.SP):
        pk = Z.echoes([4.0, 4.0 + d], [1.0, 1.0])
        assert len(pk) == 1 and abs(pk[0] - (4.0 + d / 2)) < 1e-9
    for d in (2.1 * Z.SP, 1.0):
        assert len(Z.echoes([4.0, 4.0 + d], [1.0, 1.0])) == 2


def test_unequal_pulses_shift_towards_the_stronger():
    pk = Z.echoes([4.0, 4.2], [1.0, 3.0])
    assert len(pk) == 1 and 4.1 < pk[0] < 4.2


def test_event_probabilities_sum_to_one():
    rng = np.random.default_rng(0)
    for _ in range(3):
        P, one, two = Z.exact(Z.random_firing(rng))
        assert abs(P.sum() - 1) < 1e-12 and np.all(P >= 0)


def test_one_opaque_element_by_hand():
    e, b = 0.6, 0.02
    F = dict(r=np.array([5.0]), e=np.array([e]), b=np.array([b]), t=np.array([0.0]), c=np.array([1.0]), w=np.ones((1, 4)),
             a=np.full(4, 0.25), pf=0.0, bf=0.1, tf=0.0, pc=0.0)
    P, *_ = Z.exact(F)
    assert abs(P[0] - (1 - e * Z.pdet(b / 25.0))) < 1e-12 and P[2] == 0


def test_opaque_element_hides_what_is_behind():
    F = dict(r=np.array([5.0, 9.0]), e=np.array([1.0, 1.0]), b=np.array([1.0, 1.0]), t=np.array([0.0, 0.0]), c=np.ones(2),
             w=np.ones((2, 4)), a=np.full(4, 0.25), pf=0.0, bf=0.1, tf=0.0, pc=0.0)
    P, one, two = Z.exact(F)
    assert P[2] == 0 and all(abs(m - 5.0) < 1e-9 for _, m, _ in one)
