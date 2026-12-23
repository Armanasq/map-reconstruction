"""recon3d/inertial.py against facts that need no dataset: physics, repeats with random noise, finite differences, gtsam, and made-up
walks whose every state is known."""
import numpy as np
import pytest

from recon3d.inertial import (GRAVITY, InertialOdometry, Noise, State, carry, correct_with_pose, deskew_along, made_up_walk, path, predict,
                              preintegrate, register_with_prior, start, steps)
from recon3d.odometry import LocalMap, first_per_cell
from recon3d.register import difference
from recon3d.se3 import exp_so3, log_so3, make
from tests.test_odometry import hall

STREAM, TRUTH = made_up_walk(5.0, seed=1)
A, W, DT = steps(*STREAM, 0.5, 0.6)[1:]


def error(s, r):
    return np.r_[log_so3(s.R.T @ r.R), r.v - s.v, r.p - s.p]


def test_steps_are_cut_at_both_ends():
    t = np.arange(5.0); x = t[:, None]; begin, a, _, dt = steps(t, x, x, 0.5, 2.5)
    assert begin.tolist() == [0.5, 1, 2] and a.ravel().tolist() == [0, 1, 2] and dt.tolist() == [0.5, 1, 0.5]
    with pytest.raises(ValueError):
        steps(t, x, x, -1.0, 2.0)
    with pytest.raises(ValueError):
        steps(t, x, x, 1.0, 9.0)


def test_a_tilted_sensor_at_rest_does_not_move():
    R = exp_so3(np.array([0.5, -0.3, 2.0])); n = 400
    s = preintegrate(np.tile(R.T @ -GRAVITY, (n, 1)), np.zeros((n, 3)), np.full(n, 1 / 400))
    y, _ = predict(State(R, np.zeros(3), np.zeros(3)), np.zeros((18, 18)), s)
    assert np.linalg.norm(y.v) < 1e-9 and np.linalg.norm(y.p) < 1e-9


def test_covariance_by_repeating_the_noise():
    s, n, rng = preintegrate(A, W, DT), Noise(), np.random.default_rng(0); h = 1 / np.sqrt(DT)[:, None]
    E = np.array([error(s, preintegrate(A + rng.normal(size=A.shape) * n.acc * h, W + rng.normal(size=W.shape) * n.gyro * h, DT)) for _ in range(300)])
    assert abs(np.mean(np.einsum("ni,ij,nj->n", E, np.linalg.inv(s.C), E)) - 9) < 1.0


def test_bias_jacobian_by_adding_again():
    s, d, J = preintegrate(A, W, DT), 1e-5, np.zeros((9, 6))
    for j, b in enumerate(d * np.eye(6)):
        J[:, j] = error(preintegrate(A, W, DT, -b[:3], -b[3:]), preintegrate(A, W, DT, b[:3], b[3:])) / (2 * d)
    assert np.abs(J - s.J).max() < 1e-9


def test_against_gtsam():
    gtsam = pytest.importorskip("gtsam"); n = Noise(); q = gtsam.PreintegrationParams.MakeSharedU(9.81)
    q.setGyroscopeCovariance(n.gyro ** 2 * np.eye(3)); q.setAccelerometerCovariance(n.acc ** 2 * np.eye(3)); q.setIntegrationCovariance(1e-20 * np.eye(3))
    pim, s = gtsam.PreintegratedImuMeasurements(q, gtsam.imuBias.ConstantBias()), preintegrate(A, W, DT)
    for a, w, h in zip(A, W, DT):
        pim.integrateMeasurement(a, w, h)
    o = [0, 1, 2, 6, 7, 8, 3, 4, 5]
    assert max(np.abs(s.R - pim.deltaRij().matrix()).max(), np.abs(s.v - pim.deltaVij()).max(), np.abs(s.p - pim.deltaPij()).max()) < 1e-7
    assert np.allclose(np.diag(pim.preintMeasCov())[o], np.diag(s.C), rtol=0.01)


def test_prediction_derivative_by_differences():
    x = State(exp_so3(np.array([0.3, -0.2, 1.0])), np.array([1, 0.2, -0.1]), np.array([3.0, 4, 5]), np.array([0.004, 0.001, 0]), np.array([0.1, -0.1, 0.05]))
    zero, d = np.zeros((18, 18)), 1e-5; move = lambda x: predict(x, zero, preintegrate(A, W, DT, x.bg, x.ba))[0]; y = move(x)
    F = np.array([(move(x.plus(d * e)).minus(y) - move(x.plus(-d * e)).minus(y)) / (2 * d) for e in np.eye(18)]).T
    assert np.abs(F - carry(x, preintegrate(A, W, DT, x.bg, x.ba))).max() < 1e-8


def test_filter_is_as_sure_as_it_should_be():
    nees = []
    for seed in range(12):
        stream, truth = made_up_walk(3.0, seed); rng = np.random.default_rng(seed + 50)
        P = np.diag(np.r_[[0.03] * 3, [0.1] * 3, [0.01] * 3, [0.005] * 3, [0.1] * 3, [0.1] * 3] ** 2)
        x = truth[0].plus(rng.normal(size=18) * np.sqrt(np.diag(P))); x.bg, x.ba = np.zeros(3), np.zeros(3)
        for k in range(1, len(truth)):
            x, P = predict(x, P, preintegrate(*steps(*stream, 0.1 * (k - 1), 0.1 * k)[1:], x.bg, x.ba))
            x, P = correct_with_pose(x, P, truth[k].R @ exp_so3(rng.normal(0, 0.0035, 3)), truth[k].p + rng.normal(0, 0.02, 3), 0.0035, 0.02)
        e = truth[-1].minus(x); nees.append(e @ np.linalg.solve(P, e))
    assert 13 < np.mean(nees) < 23                                        # 18, give or take 3 sqrt(2 * 18 / 12)


def lean(g, up):
    """Degrees between what a state calls down and what is down."""
    return np.degrees(np.arccos(np.clip(-g @ up / np.linalg.norm(g), -1, 1)))


def test_start_while_walking():
    rng = np.random.default_rng(0)
    for bias in (False, True):
        for k in range(0, 30, 5):
            x = TRUTH[k]; W0 = exp_so3(np.array([0.4, 0.2, 1.0]))          # any fixed frame, also a tilted one
            poses = [make(W0 @ y.R, W0 @ y.p + rng.normal(0, 0.005, 3)) for y in TRUTH[k:k + 15]]
            y, P = start(0.1 * np.arange(k, k + 15), poses, (STREAM[0], STREAM[1] - (0 if bias else x.ba), STREAM[2]))
            assert np.linalg.norm(y.v - W0 @ x.v) < 0.1 and abs(np.linalg.norm(y.g) - 9.81) < 0.05
            e = np.r_[(x.ba if bias else 0) - y.ba, W0 @ GRAVITY - y.g]     # together: the tie between the two must have the right sign
            assert e @ np.linalg.solve(P[12:, 12:], e) < 22.5             # chi-squared with 6, one in a thousand
            if not bias:
                assert lean(y.g, W0[:, 2]) < 0.6


def test_ground_alone_is_held_by_the_forecast():
    rng = np.random.default_rng(0); floor = np.c_[rng.uniform(-20, 20, (40000, 2)), rng.normal(0, 0.01, 40000)]
    world = LocalMap(); world.add(floor, np.zeros(3)); x = State(np.eye(3), np.zeros(3), np.array([0, 0, 1.5]))
    S = np.c_[rng.uniform(-10, 10, (2000, 2)), rng.normal(-1.45, 0.01, 2000)]                 # the floor seems 5 cm closer than forecast
    y, C, fit = register_with_prior(S, world, x, np.diag([0.01] * 18) ** 2)
    assert abs(y.p[2] - 1.45) < 0.01 and np.abs(y.p[:2]).max() < 0.005 and fit.weakest < 0.01 and fit.least < 0.01
    sd = np.sqrt(np.diag(C)); assert sd[8] < 0.002 and 0.009 < sd[6] < 0.0101


def test_deskew_along_by_hand():
    n = 40; way = path(State(np.eye(3), np.zeros(3), np.zeros(3)), np.arange(n) * 0.0025, np.tile([2.0, 0, 9.81], (n, 1)), np.zeros((n, 3)), np.full(n, 0.0025))
    assert np.allclose(deskew_along(np.array([[5.0, 0, 0]]), np.array([0.1]), 0.0, *way), [[5.01, 0, 0]])


def sweep(k, stream, truth, mount, rng, n=5000):
    """What a LiDAR on the walker's IMU records in the hall in the tenth of a second after truth[k]."""
    t = 0.1 * k + np.sort(rng.random(n)) * 0.0999; P = hall(n, rng)
    times, R, p = path(truth[k], *steps(*stream, 0.1 * k, 0.1 * k + 0.1)); j = np.searchsorted(times, t, "right") - 1
    b = ((t - times[j]) / 0.0025)[:, None]; where = p[j] * (1 - b) + p[np.minimum(j + 1, 40)] * b
    Q = np.einsum("nji,nj->ni", R[j], P - where) + rng.normal(0, 0.01, P.shape)
    return (Q - mount[:3, 3]) @ mount[:3, :3], t


@pytest.mark.parametrize("seed", [3, 4, 5, 6])
def test_a_known_walk_through_the_hall(seed):
    stream, truth = made_up_walk(4.0, seed=seed); rng = np.random.default_rng(1)
    mount = make(exp_so3(np.array([0.1, 3.0, 0.2])), np.array([0.05, -0.02, 0.1])); o = InertialOdometry(stream, mount)
    for k in range(38):
        o.step(*sweep(k, stream, truth, mount, rng))
    def true(t):
        k = int(t / 0.1); _, R, p = path(truth[k], *steps(*stream, 0.1 * k, t)); return make(R[-1], p[-1]) @ mount
    m, deg = difference(np.linalg.inv(true(o.times[0])) @ true(o.times[-1]), np.linalg.inv(o.poses[0]) @ o.poses[-1])
    assert len(o.poses) == 38 and m < 0.02 and deg < 0.2
    x = o.states[-1]; assert np.abs(x.bg - truth[0].bg).max() < 0.002
    down = true(o.times[-1]) @ np.linalg.inv(mount)                        # the true pose of the IMU
    assert lean(x.R.T @ x.g, down[2, :3]) < 0.5
    e = (truth[0].ba - x.ba) / np.sqrt(np.diag(o.covariances[-1])[12:15]); assert np.abs(e).max() < 4
