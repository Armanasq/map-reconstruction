"""recon3d/estimate.py against the walker of Chapter 26, solved by hand, and against itself the other way round."""
import numpy as np
import pytest

from recon3d.estimate import least_squares, predict, update

ODO = [([0, 1], [-1, 1], 1.1, .1), ([1, 2], [-1, 1], 1.0, .1), ([2, 3], [-1, 1], 1.2, .1)]
TAPE, DOOR = ([0, 3], [-1, 1], 3.0, .1), ([0], [1], 0.0, 1e-6)


def test_walker_by_hand():
    x, C, r = least_squares(ODO + [TAPE, DOOR], 4)
    assert np.allclose(x, [0, 1.025, 1.95, 3.075]) and np.isclose((r ** 2).sum(), 4 * .75 ** 2)


def test_a_free_direction_is_refused():
    with pytest.raises(ValueError, match="direction free"):
        least_squares(ODO + [TAPE], 4)


def test_filter_and_graph_agree_on_the_last_state():
    m, P, I = np.zeros(1), np.array([[1e-12]]), np.eye(1)
    for u in (1.1, 1.0, 1.2):
        m, P = predict(m, P, I, u, .01 * I)
    m, P = update(m, P, I, np.array([3.0]), .01 * I)
    x, C, _ = least_squares(ODO + [TAPE, DOOR], 4)
    assert np.isclose(m[0], x[3]) and np.isclose(P[0, 0], C[3, 3])


def test_a_position_fix_teaches_the_bias():
    m, P = np.zeros(2), np.diag([1e-6, .04])
    for _ in range(5):
        m, P = predict(m, P, np.array([[1, -1.], [0, 1]]), np.array([1.1, 0]), np.diag([1e-6, 0]))
    m, P = update(m, P, np.array([[1, 0.]]), np.array([5.0]), np.array([[1e-6]]))
    assert np.allclose(m, [5, .1], atol=1e-3)
