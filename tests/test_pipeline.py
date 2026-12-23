"""recon3d/pipeline.py on made-up walks through a made-up hall, where every pose is known. No dataset needed."""
import numpy as np
import pytest

from recon3d import pipeline as L, spires as SP
from recon3d.inertial import made_up_walk, path, steps
from recon3d.register import difference, transform
from recon3d.se3 import exp_so3, make
from tests.test_odometry import hall

RAW = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("timestamp", "f8"), ("ring", "u2")])


class MadeUp:
    """Raw sweeps of the hall, as recon3d.spires.Sweeps would hand them out: every return twice, times per return."""

    def __init__(self, seconds=5.0, seed=3, n=6000):
        self.imu, self.truth = made_up_walk(seconds, seed=seed); self.n, self.count = n, int(seconds * 10)
        self.t = 0.1 * np.arange(self.count); self.covered = ()

    def __len__(self):
        return self.count

    def pose(self, s):
        """The true IMU pose at time s."""
        k = min(int(s / 0.1 + 1e-9), self.count - 1)
        if s - 0.1 * k < 1e-9:
            return make(self.truth[k].R, self.truth[k].p)
        _, R, p = path(self.truth[k], *steps(*self.imu, 0.1 * k, s)); return make(R[-1], p[-1])

    def __getitem__(self, k):
        rng = np.random.default_rng(k); s = 0.1 * k + np.sort(rng.random(self.n)) * 0.0999
        times, R, p = path(self.truth[k], *steps(*self.imu, 0.1 * k, 0.1 * k + 0.1)); j = np.searchsorted(times, s, "right") - 1
        b = ((s - times[j]) / 0.0025)[:, None]; where = p[j] * (1 - b) + p[np.minimum(j + 1, 40)] * b
        Q = np.einsum("nji,nj->ni", R[j], hall(self.n, rng) - where) + rng.normal(0, 0.01, (self.n, 3))
        Q = transform(np.linalg.inv(L.T_IMU_LIDAR), Q)
        if k in self.covered:                                              # a hand in front of the sensor
            Q *= 0.3 / np.linalg.norm(Q, axis=1, keepdims=True)
        a = np.zeros(self.n, RAW); a["x"], a["y"], a["z"] = Q.T; a["timestamp"], a["ring"] = s, rng.integers(0, 64, self.n)
        return np.repeat(a, 2)


WALK = MadeUp()
quiet = lambda *x: None


def off(z, walk):
    """Metres and degrees between the first and the last pose, against the truth."""
    A, B = (walk.pose(t) @ np.linalg.inv(SP.T_BASE_IMU) for t in (z["t"][0], z["t"][-1]))
    return difference(np.linalg.inv(A) @ B, np.linalg.inv(z["X"][0]) @ z["X"][-1])


@pytest.fixture(scope="module")
def tracked():
    return L.track(L.Settings(), WALK, WALK.imu, log=quiet)


def test_a_known_walk(tracked):
    m, deg = off(tracked, WALK); assert len(tracked["t"]) == 50 and m < 0.03 and deg < 0.3
    up = WALK.pose(tracked["t"][-1]) @ np.linalg.inv(SP.T_BASE_IMU); lean = tracked["X"][-1][2, :3] @ up[2, :3]
    assert np.degrees(np.arccos(min(lean, 1))) < 0.7                      # the map's z is up


def test_a_restart_changes_nothing(tracked, tmp_path):
    class Dies(MadeUp):
        def __getitem__(self, k):
            if k == 37:
                raise KeyboardInterrupt
            return WALK[k]
    s = L.Settings(save_every=15); f = tmp_path / "state.npz"
    with pytest.raises(KeyboardInterrupt):
        L.track(s, Dies(), WALK.imu, f, quiet)
    z = L.track(s, WALK, WALK.imu, f, quiet)
    for name in ("t", "X", "evidence", "bias"):
        assert np.array_equal(z[name], tracked[name], equal_nan=True), name


def test_a_hand_over_the_sensor():
    w = MadeUp(); w.covered = range(25, 32); z = L.track(L.Settings(), w, w.imu, log=quiet)
    assert len(z["refused"]) == 7 and len(z["t"]) == 43 and off(z, w)[0] < 0.05 and not str(z["lost"])
    w.covered = range(25, 50); z = L.track(L.Settings(patience=1.0), w, w.imu, log=quiet)
    assert str(z["lost"]) and len(z["t"]) == 25


def sweeps(shift=0.0, count=30):
    return [(P, t + shift) for P, t in (L.read_sweep(WALK[k]) for k in range(count))]


def test_wrong_input_is_refused():
    P, t = L.read_sweep(WALK[0]); L.check_sweep(P, t); T, a, w = WALK.imu; L.check_imu(T, a, w)
    for bad in ((P, t.astype(np.float32)), (P[:500], t[:500]), (np.repeat(P, 2, 0), np.repeat(t, 2)), (P, t * 1e-3), (P, t, t.max())):
        with pytest.raises(ValueError):
            L.check_sweep(*bad)
    hole = np.r_[0:400, 420:len(T)]
    for bad in ((T, a / 9.81, w), (T, a, np.degrees(w)), (T[hole], a[hole], w[hole]), (T[::-1], a, w)):
        with pytest.raises(ValueError):
            L.check_imu(*bad)


def test_clock_and_mounting():
    angle, late = L.check_sensors(sweeps(), WALK.imu, L.T_IMU_LIDAR); assert angle < 1.5 and abs(late) < 0.005
    with pytest.raises(ValueError, match="late"):
        L.check_sensors(sweeps(0.05), WALK.imu, L.T_IMU_LIDAR)
    with pytest.raises(ValueError, match="apart"):
        L.check_sensors(sweeps(), WALK.imu, make(exp_so3(np.array([0, 0, 0.3])), np.zeros(3)) @ L.T_IMU_LIDAR)


def test_a_sensor_that_does_not_turn_is_not_judged():
    w = MadeUp(); w.imu, w.truth = made_up_walk(5.0, seed=3, sway=0.0); still = [L.read_sweep(w[k]) for k in range(30)]
    with pytest.raises(L.TooStill, match="too still"):
        L.check_sensors(still, w.imu, L.T_IMU_LIDAR)
    with pytest.raises(ValueError, match="apart"):                        # what it said without the limit, although the mounting is right
        L.check_sensors(still, w.imu, L.T_IMU_LIDAR, least_turn=0.0)


class TwoLaps:
    """Stands in for Placed: a level sensor walks round the hall twice, and its trajectory X has drifted."""

    def __init__(self, drift=0.5):
        a = np.linspace(0, 4 * np.pi, 81)[:-1]; self.t = 2.0 * np.arange(len(a)); one = lambda R, x: make(exp_so3(np.array([0, 0, R])), x)
        self.true = np.array([one(q, np.array([4 + 6 * np.cos(q), 4 * np.sin(q), 0])) for q in a]); steps_ = np.linalg.inv(self.true[:-1]) @ self.true[1:]
        X = [self.true[0]]
        for T in steps_:
            X.append(X[-1] @ T @ one(np.radians(drift), np.zeros(3)))
        self.X = np.array(X)

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        P = hall(25000, np.random.default_rng(i)); return transform(self.X[i] @ np.linalg.inv(self.true[i]), P), None


def worst(X, laps):
    return np.linalg.norm((np.linalg.inv(X[0]) @ X)[:, :3, 3] - (np.linalg.inv(laps.true[0]) @ laps.true)[:, :3, 3], axis=1).max()


def test_loops_take_the_drift_out(monkeypatch):
    laps = TwoLaps(); s = L.Settings(around=0); z = L.close_loops(s, laps, quiet)
    assert worst(laps.X, laps) > 2 and worst(z["X"], laps) < 0.6 and np.mean(z["weights"]) > 0.9
    keep = L.verify
    monkeypatch.setattr(L, "verify", lambda *a: (lambda T, q: (np.linalg.inv(T) if T is not None else T, q))(*keep(*a)))
    with pytest.raises(ValueError, match="contradict"):                   # edges the wrong way round
        L.close_loops(s, laps, quiet)


def test_an_inverted_pose_shows_in_the_overlap(tracked):
    right = L.Placed(WALK, WALK.imu, tracked["t"], tracked["X"]); wrong = L.Placed(WALK, WALK.imu, tracked["t"], np.linalg.inv(tracked["X"]))
    assert L.check_poses(right) > 0.2
    with pytest.raises(ValueError, match="agree"):
        L.check_poses(wrong)


def test_the_survey_is_cut_without_loss(monkeypatch):
    P = np.random.default_rng(0).uniform(-9, 9, (1000, 3)); a = np.zeros(1000, RAW); a["x"], a["y"], a["z"] = P.T
    monkeypatch.setattr(L, "read_pcd", lambda f: a); Q = L.survey_near("", np.array([-3, 0]), np.array([5, 4]), block=77)
    P = P.astype(np.float32); assert np.array_equal(Q, P[(P[:, 0] > -3) & (P[:, 0] < 5) & (P[:, 1] > 0) & (P[:, 1] < 4)])


def test_points_account_for_every_return(tracked):
    placed = L.Placed(WALK, WALK.imu, tracked["t"], tracked["X"]); s = L.Settings(every=10)
    n = sum(len(placed[i][0]) for i in range(0, 50, 10)); assert L.points(s, placed)["count"].sum() == n > 20_000


def area(m):
    a, b, c = (m["V"][m["F"][:, k]].astype(float) for k in range(3)); return np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2


def test_tiles_have_no_seams(tracked, tmp_path):
    placed = L.Placed(WALK, WALK.imu, tracked["t"], tracked["X"]); one = lambda side: L.surface(L.Settings(every=10, tile=side, mesh_voxel=0.1, trunc=0.3), placed, tmp_path / str(side))
    a, b = one(100.0), one(5.0); assert len(a["F"]) > 1000 and abs(area(a) - area(b)) < 1e-3 * area(a) and abs(len(a["F"]) - len(b["F"])) <= 0.001 * len(a["F"])


def test_scores_by_hand():
    g = np.arange(-5, 5, 0.1) + 0.05; floor = np.stack(np.meshgrid(g, g, [0.05]), -1).reshape(-1, 3); path_ = np.array([[0, 0, 1.5]])
    low = floor + [0, 0, 0.07]; z = L.score({"floor": floor, "low": low, "half": floor[floor[:, 0] < 0]}, path_, floor.astype(np.float32))
    assert z["floor"] == {"precision 0.05": 1, "precision 0.1": 1, "recall 0.05": 1, "recall 0.1": 1}
    assert (z["low"]["precision 0.05"], z["low"]["precision 0.1"], z["half"]["precision 0.05"]) == (0, 1, 1) and abs(z["half"]["recall 0.05"] - 0.5) < 0.01


def test_blocks_do_not_change_the_thinning():
    P = np.random.default_rng(0).uniform(-3, 3, (5000, 3)).astype(np.float32); k = np.unique(L.pack(np.floor(P.astype(float) / 0.5).astype(np.int64)), return_index=True)[1]
    for block in (300, 5000, 10**6):
        assert np.array_equal(L.one_per_voxel(P, 0.5, block), P[k].astype(float))


def test_nearest_does_not_see_its_squares():
    rng = np.random.default_rng(0); a, b = rng.uniform(-60, 60, (2, 4000, 3)) * [1, 1, 0.02]
    d = np.minimum(L.cKDTree(b).query(a)[0], 2.0); assert np.allclose(L.nearest([a, a[:9]], b, cap=2.0, side=17.0)[0], d, atol=1e-12)


def test_a_stage_is_made_once(tmp_path):
    made = []; make_ = lambda key: made.append(key) or dict(x=np.arange(3)); go = lambda needs: L.stage(tmp_path, "a", needs, make_, quiet)
    go(dict(v=1)); assert np.array_equal(go(dict(v=1))["x"], np.arange(3)) and len(made) == 1
    go(dict(v=2)); assert len(made) == 2 and not list(tmp_path.glob("*.part"))


def test_samples_lie_on_the_triangles():
    V = np.array([[0, 0, 0], [2, 0, 1], [0, 2, 1], [2, 2, 2.0]]); P = L.sample(V, np.array([[0, 1, 2], [1, 3, 2]]), area=0.001)
    assert abs(len(P) - 2 * np.sqrt(6) / 0.001) < 5 and np.abs(P[:, 2] - (P[:, 0] + P[:, 1]) / 2).max() < 1e-12
    assert np.abs(P[:, :2].mean(0) - 1).max() < 0.03 and abs(np.mean(P[:, :2].sum(1) < 2) - 0.5) < 0.03
