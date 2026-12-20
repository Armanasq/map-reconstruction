import numpy as np
from scipy.spatial.transform import Rotation

from labs.ch32 import geom as G


def scene(seed=0, n=100):
    g = np.random.default_rng(seed); X = g.uniform([-4, -2, 3], [4, 2, 12], (n, 3))
    R = Rotation.from_rotvec([0.02, 0.3, -0.01]).as_matrix(); t = np.array([0.5, 0.0, 0.1])
    u = lambda Y: Y / np.linalg.norm(Y, axis=1, keepdims=True)
    return X, R, t, u(X), u(X @ R.T + t)


def test_epipolar_error_of_a_known_tilt():
    # baseline along x, first ray along z: the epipolar plane is y = 0 in both images, so a second ray tilted by a
    # out of it is a from the plane, and the first ray is a from the plane of the second
    a = np.radians(0.7); E = G.skew([1.0, 0, 0])
    e = G.epi_err(E, np.array([[0, 0, 1.0]]), np.array([[0, np.sin(a), np.cos(a)]]))
    assert abs(e[0] - a) < 1e-12


def test_eight_point_satisfies_the_constraint_and_has_rank_two():
    X, R, t, b1, b2 = scene()
    E = G.essential_8pt(b1, b2); s = np.linalg.svd(E, compute_uv=False)
    assert np.abs(np.einsum("ni,ij,nj->n", b2, E, b1)).max() < 1e-12 and abs(s[2]) < 1e-12 and abs(s[0] - s[1]) < 1e-12
    Et = G.skew(t) @ R; Et /= np.linalg.norm(Et) / np.sqrt(2)
    assert min(np.abs(E - Et).max(), np.abs(E + Et).max()) < 1e-9


def test_decomposition_picks_the_true_motion():
    X, R, t, b1, b2 = scene(1)
    Re, te = G.decompose_E(G.essential_8pt(b1, b2), b1, b2)
    assert G.rot_err(Re, R) < 1e-8 and G.dir_err(te, t) < 1e-8


def test_triangulation_is_exact_on_exact_rays():
    X, R, t, b1, b2 = scene(2); T2 = np.eye(4); T2[:3, :3] = R; T2[:3, 3] = t
    assert np.abs(G.triangulate(np.eye(4), T2, b1, b2) - X).max() < 1e-9


def test_linear_pnp_and_refinement_recover_a_pose():
    X, R, t, _, b2 = scene(3)
    T = G.pnp_dlt(X[:6], b2[:6]); assert G.rot_err(T[:3, :3], R) < 1e-8 and np.linalg.norm(T[:3, 3] - t) < 1e-8
    T0 = T.copy(); T0[:3, 3] += 0.05; T0[:3, :3] = Rotation.from_rotvec([0.01, 0, 0]).as_matrix() @ T0[:3, :3]
    Tr = G.pnp_refine(T0, X, b2); assert G.rot_err(Tr[:3, :3], R) < 1e-9 and np.linalg.norm(Tr[:3, 3] - t) < 1e-9


def test_rotation_and_direction_errors_of_known_offsets():
    R = Rotation.from_rotvec([0, 0, np.radians(2.0)]).as_matrix()
    assert abs(G.rot_err(np.eye(3), R) - 2.0) < 1e-12
    assert abs(G.dir_err(np.array([1.0, 0, 0]), np.array([1.0, 1.0, 0])) - 45.0) < 1e-12


def test_synthetic_check_passes():
    assert G.synthetic(np.random.default_rng(32))["PASS"]
