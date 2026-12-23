"""recon3d/graph.py against facts that do not depend on it: finite differences, the geometry of the gauge, constructed walks,
chi-square statistics, and gtsam where it is installed (Chapter 30)."""
import numpy as np
import pytest

from recon3d import graph as G
from recon3d.se3 import exp_se3, inv, log_se3

SIGMA = np.r_[[0.05] * 3, np.radians([0.5] * 3)]


def walk(n=60, turn=2 * np.pi / 30):
    """A closed walk: two laps of a regular 30-gon with 1 m sides, slightly climbing so that nothing is flat."""
    X = [np.eye(4)]
    for _ in range(n - 1):
        X.append(X[-1] @ exp_se3(np.r_[1.0, 0, 0.01, 0, 0.002, turn]))
    return np.array(X)


def loops(X, every=5, lap=30, ahead=2):
    """Loops between DIFFERENT places (ahead > 0): a loop whose motion is the identity cannot see a flipped convention."""
    return [G.Edge(k - lap + ahead, k, inv(X[k - lap + ahead]) @ X[k], SIGMA, True) for k in range(lap, len(X), every)]


def noisy(edges, rng):
    return [G.Edge(e.i, e.j, e.Z @ exp_se3(rng.normal(0, e.sigma)), e.sigma, e.loop) for e in edges]


def chained(edges, X0):
    X = [X0]
    for e in edges:
        X.append(X[-1] @ e.Z)
    return np.array(X)


def test_stacked_exp_and_log_match_chapter_4():
    rng = np.random.default_rng(0); xi = np.r_[rng.normal(0, [3, 3, 3, .6, .6, .6], (50, 6)), rng.normal(0, 1e-5, (5, 6)), np.zeros((1, 6))]
    assert np.abs(G.exp(xi) - [exp_se3(x) for x in xi]).max() < 1e-9 and np.abs(G.log(G.exp(xi)) - xi).max() < 1e-9
    assert np.abs(G.log(G.exp(xi[3])) - log_se3(exp_se3(xi[3]))).max() < 1e-12


def test_jacobians_match_finite_differences():
    rng = np.random.default_rng(1); h = 1e-6
    A, B, C = (G.exp(rng.normal(0, [1, 1, 1, .15, .15, .15], (20, 6))) for _ in range(3)); sigma = np.tile(SIGMA, (20, 1))
    _, J_i, J_j = G.linearize(C, sigma, A, B)
    for k in range(6):
        d = np.zeros(6); d[k] = h; up, down = G.exp(d), G.exp(-d)
        left = (G.linearize(C, sigma, A @ up, B)[0] - G.linearize(C, sigma, A @ down, B)[0]) / (2 * h)
        right = (G.linearize(C, sigma, A, B @ up)[0] - G.linearize(C, sigma, A, B @ down)[0]) / (2 * h)
        assert np.abs(left - J_i[:, :, k]).max() < 1e-5 * np.abs(J_i).max() and np.abs(right - J_j[:, :, k]).max() < 1e-5 * np.abs(J_j).max()


def test_moving_everything_together_changes_nothing():
    X = walk(); E = G.odometry_edges(X, SIGMA) + loops(X); E = noisy(E, np.random.default_rng(2))
    H, _, _ = G.normal_equations(E, X); free = np.vstack([G.adjoint(inv(x)) for x in X])
    lam = np.linalg.eigvalsh(H.toarray())
    assert np.abs(lam[:6]).max() < 1e-10 * lam[-1] and lam[6] > 1e-8 * lam[-1]
    assert np.abs(H @ free).max() < 0.05 * np.abs(H).max()                       # exact only where residuals vanish
    H, _, _ = G.normal_equations(G.odometry_edges(X, SIGMA) + loops(X), X); assert np.abs(H @ free).max() < 1e-9 * np.abs(H).max()


def test_returns_the_truth_from_a_bent_start():
    X = walk(120); E = G.odometry_edges(X, SIGMA) + loops(X)
    bent = np.array([exp_se3(np.r_[0, 0, 0, 0, 0, 0.004 * k]) @ x for k, x in enumerate(X)]); bent[0] = X[0]
    s = G.solve(E, bent)
    assert s.converged and s.cost < 1e-12 and np.abs(s.X - X).max() < 1e-8


def test_a_flipped_loop_is_noticed():
    X = walk(120); E = G.odometry_edges(X, SIGMA) + [G.Edge(e.j, e.i, e.Z, e.sigma, True) for e in loops(X)]
    s = G.solve(E, X); assert s.cost > s.freedom + 20 * np.sqrt(2 * s.freedom)       # 20 standard deviations of an honest cost


def test_cost_and_covariance_are_honest():
    """200 noisy copies of one graph: the cost averages its degrees of freedom, and the errors of a pose match its covariance."""
    rng = np.random.default_rng(3); X = walk(45); E = G.odometry_edges(X, SIGMA) + loops(X); costs, nees, rel = [], [], []
    for _ in range(200):
        s = G.solve(noisy(E, rng), X); costs.append(s.cost)
        e = log_se3(inv(s.X[22]) @ X[22]); nees.append(e @ np.linalg.solve(s.covariance(22), e))
        d = log_se3(inv(inv(s.X[10]) @ s.X[40]) @ inv(X[10]) @ X[40]); rel.append(d @ np.linalg.solve(s.relative_covariance(10, 40), d))
    assert abs(np.mean(costs) - s.freedom) < 4 * np.sqrt(2 * s.freedom / 200)
    assert abs(np.mean(nees) - 6) < 4 * np.sqrt(12 / 200) and abs(np.mean(rel) - 6) < 4 * np.sqrt(12 / 200)


def test_the_held_pose_does_not_move_and_has_no_uncertainty():
    X = walk(); s = G.solve(noisy(G.odometry_edges(X, SIGMA) + loops(X), np.random.default_rng(4)), X, hold=7)
    assert np.array_equal(s.X[7], X[7]) and not s.covariance(7).any() and s.covariance(7, 8)[6:, 6:].any()


def test_false_loops_are_switched_off_and_true_ones_kept():
    rng = np.random.default_rng(5); X = walk(120); E = noisy(G.odometry_edges(X, SIGMA) + loops(X), rng); true = len(E)
    clean = G.solve(E, X); false = [G.Edge(int(a), int(a) + 15, np.eye(4), SIGMA, True) for a in rng.integers(0, 100, 12)]
    s, _ = G.solve_robust(E + false, chained(E[:119], X[0])); off = s.weights == 0
    assert off[true:].all() and off[:true].sum() <= 2 and np.linalg.norm(s.X[:, :3, 3] - clean.X[:, :3, 3], axis=1).max() < 0.05
    plain = G.solve(E + false, X); assert np.linalg.norm(plain.X[:, :3, 3] - clean.X[:, :3, 3], axis=1).max() > 1


def test_gnc_weight_by_hand():
    # limit 1, mu 1: full weight up to 1/2, none from 2 on, and sqrt(2) - 1 at 1
    assert np.allclose(G.gnc_weight(np.array([0.5, 1.0, 2.0, 0.0]), 1.0, 1.0), [1, np.sqrt(2) - 1, 0, 1])


def test_refuses_a_graph_in_pieces():
    X = walk(10); E = [e for e in G.odometry_edges(X, SIGMA) if e.i != 4]
    with pytest.raises(ValueError, match="5 of the 10 poses"):
        G.solve(E, X)


def test_agrees_with_gtsam():
    gtsam = pytest.importorskip("gtsam"); X = walk(120)
    E = noisy(G.odometry_edges(X, SIGMA) + loops(X), np.random.default_rng(6)); g, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
    swap = np.r_[3:6, 0:3]; model = gtsam.noiseModel.Diagonal.Sigmas(SIGMA[swap])
    g.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(X[0]), gtsam.noiseModel.Diagonal.Sigmas(np.full(6, 1e-6))))
    for k, x in enumerate(X):
        v.insert(k, gtsam.Pose3(x))
    for e in E:
        g.add(gtsam.BetweenFactorPose3(e.i, e.j, gtsam.Pose3(e.Z), model))
    p = gtsam.LevenbergMarquardtParams(); p.setRelativeErrorTol(1e-15); p.setAbsoluteErrorTol(1e-15); r = gtsam.LevenbergMarquardtOptimizer(g, v, p).optimize()
    s = G.solve(E, X); theirs = np.array([r.atPose3(k).matrix() for k in range(len(X))])
    assert np.abs(s.X - theirs).max() < 1e-6 and abs(s.cost - 2 * g.error(r)) < 1e-6 * s.cost
    C = gtsam.Marginals(g, r).marginalCovariance(50)[np.ix_(swap, swap)]; assert np.abs(C - s.covariance(50)).max() < 1e-4 * np.abs(C).max()


def test_carry_moves_sweeps_with_their_keyframe():
    X = walk(12); key = np.array([0, 4, 8]); M = exp_se3([1, 2, 3, .1, .2, .3]); new = X[key].copy(); new[1] = M @ new[1]
    Y = G.carry(X, key, new)
    assert np.allclose(Y[:4], X[:4]) and np.allclose(Y[4:8], M @ X[4:8]) and np.allclose(Y[8:], X[8:])


def test_keyframes_by_hand():
    X = np.tile(np.eye(4), (10, 1, 1)); X[:, 0, 3] = 0.3 * np.arange(10); assert G.keyframes(X).tolist() == [0, 4, 8]


def test_keyframes_take_radians():
    # turning on the spot, 4 degrees a pose: the first turn of 15 degrees or more is the fourth. Read as degrees, 0.26 keeps every pose
    X = np.array([exp_se3(np.r_[0, 0, 0, 0, 0, np.radians(4) * k]) for k in range(10)])
    assert G.keyframes(X, 1.0, np.radians(15)).tolist() == G.keyframes(X).tolist() == [0, 4, 8]


def test_place_seen_facing_another_way():
    rng = np.random.default_rng(7); P = np.c_[rng.uniform(-30, 30, (4000, 2)), rng.uniform(-1, 8, 4000)]
    a = np.radians(42); R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    A, B = G.describe_place(P @ R.T), G.describe_place(P)                       # A: the same place, points turned by +42 deg = 7 sectors
    d, shift = G.place_distance(A, B); assert d < 0.01 and shift == 7 and np.allclose(G.ring_key(A), G.ring_key(B), atol=0.02)
    other = np.c_[rng.uniform(-30, 30, (4000, 2)), rng.uniform(-1, 8, 4000)]; other[:, 2] *= other[:, 0] > 0
    assert G.place_distance(G.describe_place(other), B)[0] > 5 * d


def test_place_distance_matches_the_loop_it_replaces():
    rng = np.random.default_rng(8); A, B = (rng.uniform(0, 5, (20, 60)) * (rng.random((20, 60)) > 0.7) for _ in range(2)); A[:, :9] = 0; best = []
    for s in range(200):
        Bs = np.roll(B, s, axis=1); a, b = np.linalg.norm(A, axis=0), np.linalg.norm(Bs, axis=0); m = (a > 0) & (b > 0)
        best.append(1 - np.mean((A[:, m] * Bs[:, m]).sum(0) / (a[m] * b[m])))
    d, s = G.place_distance(A, B); assert s == int(np.argmin(best)) and abs(d - min(best)) < 1e-12
