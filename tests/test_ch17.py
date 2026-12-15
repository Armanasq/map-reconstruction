import numpy as np
from labs.ch17.carve import ray_keys, update, LMIN, LMAX, LFREE


def test_ray_keys_hand():
    k, _ = ray_keys([[0.05] * 3], [[0.35, 0.05, 0.05]])
    assert k.tolist() == [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    k, _ = ray_keys([[0.05] * 3], [[0.25, 0.27, 0.05]])
    assert k.tolist() == [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 2, 0]]
    assert len(ray_keys([[0.01] * 3], [[0.09] * 3])[0]) == 0


def test_update_clamps():
    L = np.zeros(1, np.float32); update(L, [], [0])
    for _ in range(10):
        update(L, [0], [])
    assert abs(L[0] - LMIN) < 1e-6 and abs(LMIN + 2) < 0.01
    L = np.zeros(1, np.float32)
    for _ in range(5):
        update(L, [], [0])
    assert abs(L[0] - LMAX) < 1e-6
    for _ in range(3):
        update(L, [0], [])
    assert abs(L[0] - (LMAX + 3 * LFREE)) < 1e-5 and abs(L[0] - 2.295) < 0.01
