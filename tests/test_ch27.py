import numpy as np
from scipy.spatial.transform import Rotation

from labs.ch27 import register as R


def room(n=20000, seed=0):
    """Points on the floor and three walls of a 10 x 8 x 3 m room: no direction is unconstrained."""
    g = np.random.default_rng(seed); u = g.random((n, 2)); k = g.integers(0, 4, n); p = np.zeros((n, 3))
    p[k == 0] = np.c_[10 * u[k == 0, 0], 8 * u[k == 0, 1], np.zeros((k == 0).sum())]
    p[k == 1] = np.c_[np.zeros((k == 1).sum()), 8 * u[k == 1, 0], 3 * u[k == 1, 1]]
    p[k == 2] = np.c_[10 * u[k == 2, 0], np.zeros((k == 2).sum()), 3 * u[k == 2, 1]]
    p[k == 3] = np.c_[10 * u[k == 3, 0], 8 * np.ones((k == 3).sum()), 3 * u[k == 3, 1]]
    return p - [5, 4, 1]


def moved():
    T = np.eye(4); T[:3, :3] = Rotation.from_rotvec([0, 0, np.radians(2)]).as_matrix(); T[:3, 3] = [0.15, -0.1, 0.05]
    return T


def test_err_of_a_known_transform():
    T = moved(); t, r = R.err(np.eye(4), T)
    assert abs(t - np.linalg.norm([0.15, -0.1, 0.05])) < 1e-12 and abs(r - 2) < 1e-9


def test_perturbation_has_the_requested_size():
    g = np.random.default_rng(1)
    for lev in (0.25, 4.0):
        assert abs(np.linalg.norm(R.perturb(g, "t", lev)[:3, 3]) - lev) < 1e-12
    for lev in (5.0, 90.0):
        assert abs(R.err(np.eye(4), R.perturb(g, "r", lev))[1] - lev) < 1e-9


def test_ndt_recovers_a_known_transform():
    p = room() + [0.37, 0.21, 0.43]; T = moved(); src = (p - T[:3, 3]) @ T[:3, :3]   # src = T^-1 p
    est = R.NDT(p).align(src, np.eye(4)); t, r = R.err(T, est)
    assert t < 0.01 and r < 0.1


def test_ndt_fails_when_planes_lie_on_cell_boundaries():
    """A plane exactly on a cell face: a small move drops half its points into empty cells (Section 27.4)."""
    p = room(); T = moved(); src = (p - T[:3, 3]) @ T[:3, :3]
    assert R.err(T, R.NDT(p).align(src, np.eye(4)))[0] > 0.05


def test_ndt_constants_match_magnusson():
    n = R.NDT(room())                                                      # d1 < 0 < d2 for a 0.55 outlier ratio
    assert n.d1 < 0 < n.d2


def test_point_to_plane_recovers_a_known_transform():
    p = room(); T = moved(); src = (p - T[:3, 3]) @ T[:3, :3]
    S, Tt = R.cloud(src, 0.1), R.cloud(p, 0.1); t, r = R.err(T, R.local("p2l", S, Tt, np.eye(4)))
    assert t < 0.01 and r < 0.1


def test_numpy_icp_hand_example():
    from labs.ch27 import icp
    P = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0.]]); Q = np.array([[1, 1, 0], [1, 3, 0], [0, 1, 0.]])
    R, t = icp.kabsch(P, Q)
    assert np.allclose(R, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12) and np.allclose(t, [1, 1, 0], atol=1e-12)


def test_numpy_p2l_matches_open3d():
    """Independent answer: Open3D's point-to-plane ICP on the same room, same start, same correspondence distance."""
    import open3d as o3d
    from scipy.spatial.transform import Rotation
    from labs.ch27 import icp
    rng = np.random.default_rng(3)
    g = np.linspace(-4, 4, 41)
    a, b = np.meshgrid(g, g)
    walls = [np.c_[a.ravel(), b.ravel(), np.full(a.size, -1.5)], np.c_[a.ravel(), np.full(a.size, 4.0), b.ravel() * .4],
             np.c_[np.full(a.size, 4.0), a.ravel(), b.ravel() * .4], np.c_[np.full(a.size, -3.0), a.ravel(), b.ravel() * .4]]
    tgt = np.vstack(walls) + rng.normal(0, 0.005, (4 * a.size, 3))
    Tk = np.eye(4); Tk[:3, :3] = Rotation.from_rotvec(np.radians(3) * np.array([.3, .2, .93]) / np.linalg.norm([.3, .2, .93])).as_matrix(); Tk[:3, 3] = [.24, -.15, .1]
    src = (tgt - Tk[:3, 3]) @ Tk[:3, :3]
    T, _ = icp.icp_p2l(src, tgt, iters=60, maxd=1.0)
    S = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(src)); Tt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(tgt))
    Tt.normals = o3d.utility.Vector3dVector(icp.normals(tgt))
    reg = o3d.pipelines.registration
    To = reg.registration_icp(S, Tt, 1.0, np.eye(4), reg.TransformationEstimationPointToPlane(), reg.ICPConvergenceCriteria(max_iteration=60)).transformation
    for A in (T, To):
        D = np.linalg.inv(Tk) @ A
        assert np.linalg.norm(D[:3, 3]) < 1e-3 and np.degrees(np.linalg.norm(Rotation.from_matrix(D[:3, :3]).as_rotvec())) < 0.01
    D = np.linalg.inv(To) @ T
    assert np.linalg.norm(D[:3, 3]) < 1e-4


def test_exercise_takes_the_kabsch_of_section_27_1():
    """The function a reader has after Section 27.1 returns one 4 x 4 matrix; one that turns the wrong way must not agree."""
    from labs.ch27.exercise import hand_example
    from recon3d.exercise import compare
    from recon3d.register import kabsch
    assert compare(hand_example(kabsch))
    assert not compare(hand_example(lambda P, Q: np.linalg.inv(kabsch(P, Q))))
