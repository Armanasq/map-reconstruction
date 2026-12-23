"""recon3d.metrics: the paired block bootstrap and the detectable difference (Chapters 13, 41 and 42)."""
import numpy as np
from scipy.spatial.transform import Rotation
from recon3d.metrics import ate, block_key, detectable, first_pose, fitted, nearest, paired_boot


def test_block_key_floors_and_keeps_negative_squares_apart():
    p = np.array([[0.5, 0.5, 9], [9.9, 9.9, 9], [10.0, 0.5, 9], [25.0, 31.0, 9], [-0.1, 0.5, 9]])
    assert block_key(p).tolist() == [0, 0, 100000, 200003, -100000]


def test_paired_boot_gives_the_standard_error_of_a_mean_and_cancels_what_is_shared():
    rng = np.random.default_rng(1)
    b = rng.normal(0, 1, 400); k = np.repeat(np.arange(400), 5)            # 400 blocks, five equal values in each
    x = b[k]; y = x + 0.1
    bx, by = paired_boot([k, k], [x, y], 4000)
    assert abs(bx.std() / (b.std() / 20) - 1) < 0.05                       # sd / sqrt(400), not sd / sqrt(2000)
    assert np.allclose(by - bx, 0.1)                                       # the shared part leaves no spread


def test_detectable_is_found_four_times_in_five():
    z = np.random.default_rng(2).normal(detectable(1.0), 1.0, 200_000)
    assert abs((np.abs(z) > 1.96).mean() - 0.80) < 0.005


def walk(n=200, seed=3):
    rng = np.random.default_rng(seed); t = np.arange(n) * 0.05; T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3] = Rotation.from_rotvec(np.c_[0 * t, 0 * t, 0.3 * t]).as_matrix(); T[:, :3, 3] = np.cumsum(rng.normal(0, 0.1, (n, 3)), 0)
    return t, T


def moved(T, scale=1.01):
    M = np.eye(4); M[:3, :3] = Rotation.from_euler("z", 30, degrees=True).as_matrix(); M[:3, 3] = [5, -3, 1]
    X = T.copy(); c = T[:, :3, 3].mean(0); X[:, :3, 3] = c + scale * (T[:, :3, 3] - c); return M @ X


def test_ate_of_a_scaled_and_moved_copy():
    t, T = walk(); X = moved(T); c = T[:, :3, 3].mean(0)
    by_hand = 0.01 * np.sqrt(((T[:, :3, 3] - c) ** 2).sum(1).mean())       # a rigid fit cannot undo the 1 %
    assert abs(ate((t, T), (t, X))[0] - by_hand) < 1e-10
    assert ate((t, T), (t, X), align=lambda G, T: fitted(G, T, scale=True))[0] < 1e-12
    assert ate((t, T), (t, moved(T, 1.0)), align=first_pose)[0] < 1e-12


def test_nearest_keeps_only_close_times_and_takes_the_closer_neighbour():
    t, T = walk(); q = np.array([0.004, 0.02, 0.046, 0.1])
    kept, G, _ = nearest((t, T), (q, T[:4]))
    assert kept.tolist() == [0.004, 0.046, 0.1] and np.array_equal(G, T[[0, 1, 2]])


def test_ate_agrees_with_the_lab_of_chapter_41():
    from labs.ch41.protocol import variants
    t, T = walk(); rng = np.random.default_rng(4); X = moved(T, 1.0); X[:, :3, 3] += rng.normal(0, 0.05, (len(t), 3)); k = slice(2, 190, 7)
    lab = variants((t, T), t[k] + 0.003, X[k]); mine = lambda **a: ate((t, T), (t[k] + 0.003, X[k]), **a)[0]
    for name, a in dict(A={}, B=dict(align=lambda G, T: fitted(G, T, True)), C=dict(pair=nearest), E=dict(align=first_pose), F=dict(statistic=np.median)).items():
        assert abs(lab[name]["ate_m"] - mine(**a)) < 1e-12, name
