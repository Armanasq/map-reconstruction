"""recon3d.accumulate (Chapter 15): sums by hand, any order and any pieces give the same map, the outlier filter against Open3D and the lab."""
import numpy as np
import pytest

from recon3d import accumulate as A, voxels


def cloud(n=20_000, seed=0):
    return np.random.default_rng(seed).normal(0, 1, (n, 3))


def test_means_by_hand_with_a_negative_cell():
    t = A.table(np.array([[0.002, 0, 0], [0.008, 0, 0], [-0.004, 0, 0], [0.012, 0.001, 0]]), 0.01)
    assert voxels.unpack(t.key)[:, 0].tolist() == [-1, 0, 1] and t.count.tolist() == [1, 2, 1]
    assert np.allclose(t.means()[:, 0], [-0.004, 0.005, 0.012])


def test_pieces_and_order_do_not_matter():
    p = cloud(); whole = A.table(p, 0.1)
    pieces = A.accumulate(iter(np.array_split(p[np.random.default_rng(1).permutation(len(p))], 37)), 0.1, batch=1500)
    assert np.array_equal(whole.key, pieces.key) and np.array_equal(whole.count, pieces.count) and np.allclose(whole.total, pieces.total)
    assert whole.count.sum() == len(p) and np.allclose(whole.total.sum(0), p.sum(0))
    with pytest.raises(ValueError):
        A.merge(whole, A.table(p, 0.2))


def test_agrees_with_the_lab_and_with_thin(tmp_path):
    from labs.ch15.accumulate import voxelize
    from recon3d.cloud import thin
    p = cloud(5000).astype(np.float32); np.save(tmp_path / "0.npy", np.c_[p, np.zeros(len(p), np.float32)]); v = voxelize(tmp_path)
    t = A.table(p.astype(np.float64), 0.01)
    assert np.array_equal(v["n"], t.count) and np.allclose(v["p"], t.means(), atol=1e-9)
    a, b = thin(p.astype(np.float64), 0.2), A.table(p.astype(np.float64), 0.2).means()
    assert np.allclose(a[np.lexsort(a.T)], b[np.lexsort(b.T)])


def test_lookup():
    assert A.lookup(np.array([2, 5, 9]), np.array([20, 50, 90]), np.array([5, 1, 9, 10])).tolist() == [50, 0, 90, 0]


def test_outlier_filter_against_open3d_and_a_plane():
    o3d = pytest.importorskip("open3d"); g = np.random.default_rng(15); u = np.arange(0, 2, 0.02)
    plane = np.c_[np.repeat(u, len(u)), np.tile(u, len(u)), g.normal(0, 0.002, len(u) ** 2)]
    far = np.c_[g.uniform(0, 2, (100, 2)), g.choice([-1, 1], 100) * g.uniform(0.3, 1, 100)]; X = np.r_[plane, far]
    keep = A.keep_dense(X); pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X)); _, kept = pc.remove_statistical_outlier(20, 2.0)
    theirs = np.zeros(len(X), bool); theirs[np.asarray(kept)] = True
    assert np.array_equal(keep, theirs) and not keep[len(plane):].any() and keep[:len(plane)].mean() > 0.99
