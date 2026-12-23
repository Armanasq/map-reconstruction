"""recon3d/odometry.py against facts that need no dataset: a room flown through on a known path, and trajectories with known faults."""
import numpy as np
import pytest

import recon3d.odometry as odometry
from recon3d.odometry import (LocalMap, Odometry, ate, block_bootstrap, cube_number, deskew, drift, first_per_cell,
                              register_to_map, twist_between)
from recon3d.register import difference, exp


def hall(n, rng):
    """n points on the floor and the walls of a 24 x 18 x 5 m hall with two pillars, the origin inside."""
    u, v, k = rng.random(n), rng.random(n), rng.integers(0, 7, n)
    faces = np.stack([np.c_[24 * u - 8, 18 * v - 9, 0 * u - 1.5], np.c_[24 * u - 8, 18 * v - 9, 0 * u - 1.5], np.c_[0 * u - 8, 18 * u - 9, 5 * v - 1.5],
                      np.c_[0 * u + 16, 18 * u - 9, 5 * v - 1.5], np.c_[24 * u - 8, 0 * u - 9, 5 * v - 1.5], np.c_[24 * u - 8, 0 * u + 9, 5 * v - 1.5],
                      np.c_[0 * u + 9, 2 * u + 3, 5 * v - 1.5]])
    return faces[k, np.arange(n)]


def flight(twist, count, n=8000, noise=0.01, seed=0):
    """Sweeps of a sensor that flies through the hall with a constant twist: [(points, times)]."""
    rng = np.random.default_rng(seed); out = []
    for k in range(count):
        t = 0.1 * k + np.sort(rng.random(n)) * 0.1; P = hall(n, rng)
        T = np.array([exp(twist * s) for s in t])
        out.append((np.einsum("nji,nj->ni", T[:, :3, :3], P - T[:, :3, 3]) + rng.normal(0, noise, P.shape), t))
    return out


TURN = np.r_[0, 0, np.radians(18), 1.2, 0, 0]


@pytest.mark.parametrize("passes, limit", [(1, 0.03), (2, 0.03)])
def test_a_known_flight(passes, limit):
    o = Odometry(passes=passes)
    for P, t in flight(TURN, 15):
        o.step(P, t)
    first = exp(TURN * o.times[0])
    m, deg = difference(np.linalg.inv(first) @ exp(TURN * o.times[-1]), o.poses[-1])
    assert m < limit and deg < 0.2


def test_the_flight_notices_time_running_backwards():
    class Backwards(Odometry):
        def ready(self, P, t, t0):
            Q = deskew(P, 2 * t0 - t, t0, self.twist)
            return Q[first_per_cell(Q, self.cell)]
    ends = []
    for kind in (Odometry, Backwards):
        o = kind()
        for P, t in flight(TURN * [1, 1, 3, 1, 1, 1], 10):
            o.step(P, t)
        true = np.linalg.inv(exp(TURN * [1, 1, 3, 1, 1, 1] * o.times[0])) @ exp(TURN * [1, 1, 3, 1, 1, 1] * o.times[-1])
        rough = np.median([f.rms for f in o.fits]); ends.append((difference(true, o.poses[-1])[0], rough))
    assert ends[1][1] > 2 * ends[0][1]                                    # the walls get thick even where the pose survives


def test_map_keeps_the_first_and_forgets_the_far():
    m = LocalMap(limit=20); a = np.full((25, 3), 0.5) + np.arange(25)[:, None] * 1e-3
    m.add(a, np.zeros(3)); assert np.array_equal(m.points, a[:20])
    m.add(np.array([[0.1, 0.1, 0.1], [90.0, 0, 0], [1.5, 0, 0]]), np.zeros(3)); assert len(m.points) == 21
    m.add(np.zeros((0, 3)), np.array([60.0, 0, 0])); assert len(m.points) == 21
    m.add(np.array([[200.0, 0, 0]]), np.array([200.0, 0, 0])); assert np.array_equal(m.points, [[200.0, 0, 0]])


def test_cubes_do_not_merge_at_zero():
    n = cube_number(np.array([[0.2, 0.2, 0.2], [0.9, 0.1, 0.3], [-0.1, 0.1, 0.1], [0.2, 1.0, 0.2]]), 1.0)
    assert n[0] == n[1] and len(set(n.tolist())) == 3
    assert first_per_cell(np.array([[0.2, 0, 0], [5, 0, 0], [0.3, 0, 0]]), 1.0).tolist() == [0, 1]


def test_planes_only_where_flat():
    rng = np.random.default_rng(0); m = LocalMap(limit=1000)
    m.add(np.r_[np.c_[rng.uniform(-3, 3, (3000, 2)), rng.normal(0, 0.005, 3000)], rng.uniform(9, 11, (4000, 3))], np.zeros(3))
    i, middle, N = m.planes(np.array([[0, 0, 0.2], [0, 0, 5.0], [10, 10, 10]]))
    assert 0 in i and 1 not in i and abs(N[0, 2]) > 0.99 and abs(middle[0, 2]) < 0.02


def test_too_little_to_register_is_an_error():
    m = LocalMap(); m.add(np.random.default_rng(0).uniform(-1, 1, (100, 3)), np.zeros(3))
    with pytest.raises(ValueError):
        register_to_map(np.full((60, 3), 50.0), m, np.eye(4))


def round_room(n, rng):
    """n points on the wall and the floor of a round room, radius 5 m: a turn about its axis changes nothing."""
    a, wall = rng.uniform(0, 2 * np.pi, n), rng.random(n) < 0.6; r = np.where(wall, 5, 5 * np.sqrt(rng.random(n)))
    return np.c_[r * np.cos(a), r * np.sin(a), np.where(wall, rng.uniform(-1, 3, n), -1.0)] + rng.normal(0, 0.01, (n, 3))


def test_the_fit_reports_a_free_turn():
    rng = np.random.default_rng(0); found = {}
    for room in (round_room, hall):
        world = LocalMap(); world.add(room(40000, rng), np.zeros(3))
        found[room] = register_to_map(room(1500, rng), world, exp(np.r_[0, 0, np.radians(5), 0, 0, 0]))
    free, held = found[round_room], found[hall]
    assert free.converged and free.weakest > 0.2 and difference(np.eye(4), free.T)[1] > 4        # wrong, and only `least` says so
    assert free.least < 0.01 < held.least and abs(free.motion[2]) > 0.99, (free.least, held.least, free.motion)
    assert difference(np.eye(4), held.T)[1] < 0.3 and np.linalg.norm(free.centre) < 2 and 3 < free.arm < 6


def test_the_evidence_does_not_touch_the_poses(monkeypatch):
    flown = []
    for blind in (False, True):
        if blind:
            monkeypatch.setattr(odometry, "observability", lambda S, N: (np.full(6, np.nan), np.full((6, 6), np.nan), np.full(3, np.nan), np.nan))
        o = Odometry(); [o.step(P, t) for P, t in flight(TURN, 6)]; flown.append((np.array(o.poses), o.fits[-1].least))
    assert np.array_equal(flown[0][0], flown[1][0]) and flown[0][1] > 0.01 and np.isnan(flown[1][1])


def test_deskew_by_hand():
    P, late = np.array([[10.0, 0, 0]]), np.array([0.1])
    assert np.allclose(deskew(P, late, 0.0, np.r_[0, 0, np.radians(90), 0, 0, 0]), [[10 * np.cos(np.pi / 20), 10 * np.sin(np.pi / 20), 0]])
    assert np.allclose(deskew(P, late, 0.0, np.r_[0, 0, 0, 1.2, 0, 0]), [[10.12, 0, 0]])
    A = exp(np.array([0.1, 0.2, -0.3, 1, 2, 3])); assert np.allclose(twist_between(A, A @ exp(TURN * 0.1), 0.1), TURN)


def straight(n=101):
    G = np.tile(np.eye(4), (n, 1, 1)); G[:, 0, 3] = np.arange(n); return G


def test_drift_finds_the_bend_and_ate_ignores_the_origin():
    G = straight(); X = G.copy(); X[51:] = G[50] @ exp(np.r_[0, 0, np.radians(5), 0, 0, 0]) @ np.linalg.inv(G[50]) @ G[51:]
    d = drift(X, G, 20.0)
    assert np.allclose(d[:, 1], [0, 0, 0, 0, 100 * 20 * np.sin(np.radians(2.5)) / 20, 200 * np.sin(np.radians(2.5)), 0, 0], atol=1e-6)
    away = exp(np.array([0.3, -1.0, 2.0, 5, 6, 7])); assert abs(ate(away @ X, G) - ate(X, G)) < 1e-9 and ate(away @ G, G) < 1e-9
    assert np.allclose(drift(away @ X, G, 20.0), d, atol=1e-6)


def test_drift_of_a_scale_error():
    G = straight(); X = G.copy(); X[:, :3, 3] *= 1.01
    assert np.allclose(drift(X, G, 50.0)[:, 1], 1.0) and len(drift(G, G, 500.0)) == 0


def test_block_bootstrap():
    rng = np.random.default_rng(1); x = rng.normal(size=400)
    assert abs(block_bootstrap(x) / (x.std() / 20) - 1) < 0.25             # independent values: the textbook formula
    y = np.repeat(rng.normal(size=40), 10); assert block_bootstrap(y) > 2 * y.std() / 20
