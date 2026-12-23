"""Property tests for recon3d.se3 (Chapter 4). Each property is checked on many random cases from a fixed seed, and
every formula with an independent implementation is compared against SciPy's Rotation.

    python -m pytest tests            or            python tests/test_ch04.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recon3d import se3                                              # noqa: E402

RNG = np.random.default_rng(4)
N = 500


def rand_quat(n=N):
    q = RNG.normal(size=(n, 4)); return q / np.linalg.norm(q, axis=1, keepdims=True)


def rand_rotvec(n=N, max_angle=np.pi):
    a = RNG.normal(size=(n, 3)); a /= np.linalg.norm(a, axis=1, keepdims=True)
    return a * RNG.uniform(0, max_angle, (n, 1))


def test_quat_to_rot_matches_scipy_and_double_cover():
    for q in rand_quat():
        R = se3.quat_to_rot(q)
        assert np.abs(R - Rotation.from_quat(q).as_matrix()).max() < 1e-12
        assert np.abs(R - se3.quat_to_rot(-q)).max() < 1e-12
        assert np.abs(R @ R.T - np.eye(3)).max() < 1e-12 and abs(np.linalg.det(R) - 1) < 1e-12


def test_rot_to_quat_round_trip():
    for q in rand_quat():
        q2 = se3.rot_to_quat(se3.quat_to_rot(q)); q = q if q[3] >= 0 else -q
        assert np.abs(q2 - q).max() < 1e-12


def test_rot_to_quat_at_half_turns():
    for a in np.eye(3):
        assert np.abs(se3.rot_to_quat(se3.exp_so3(np.pi * a)) - np.r_[a, 0]).max() < 1e-15


def test_hamilton_product_is_matrix_product():
    for a, b in zip(rand_quat(), rand_quat()):
        assert np.abs(se3.quat_to_rot(se3.qmul(a, b)) - se3.quat_to_rot(a) @ se3.quat_to_rot(b)).max() < 1e-12


def test_scalar_first_misread_of_the_spires_extrinsic():
    # configs/sensor.yaml of the dataset tools: q_xyzw = [0, 0, 1, 0], 180 deg about z. Read as w, x, y, z it is
    # (w = 0, x = 0, y = 1, z = 0), 180 deg about y.
    assert np.abs(se3.quat_to_rot([0, 0, 1, 0]) - np.diag([-1.0, -1, 1])).max() < 1e-15
    assert np.abs(se3.quat_to_rot([0, 0, 1, 0], order="wxyz") - np.diag([-1.0, 1, -1])).max() < 1e-15


def test_exp_matches_scipy_and_log_inverts_it():
    near_pi = rand_rotvec(50); near_pi *= (np.pi - 1e-7) / np.linalg.norm(near_pi, axis=1, keepdims=True)
    for W, tol in ((rand_rotvec(max_angle=np.pi - 1e-3), 1e-9), (rand_rotvec(50, 1e-9), 1e-15), (near_pi, 1e-6)):
        for w in W:
            R = se3.exp_so3(w)
            assert np.abs(R - Rotation.from_rotvec(w).as_matrix()).max() < 1e-12
            assert np.abs(se3.log_so3(R) - w).max() < tol, (w, se3.log_so3(R))


def test_log_near_pi_is_accurate():
    for w in rand_rotvec(200):
        w = w / np.linalg.norm(w) * (np.pi - 1e-4)
        assert np.abs(se3.log_so3(se3.exp_so3(w)) - w).max() < 1e-9


def test_se3_exp_log_round_trip():
    for rho, phi in zip(RNG.normal(size=(N, 3)) * 5, rand_rotvec(max_angle=3.0)):
        xi = np.r_[rho, phi]
        assert np.abs(se3.log_se3(se3.exp_se3(xi)) - xi).max() < 1e-9


def test_inverse_and_composition():
    for q, t in zip(rand_quat(), RNG.normal(size=(N, 3)) * 100):
        T = se3.make(se3.quat_to_rot(q), t)
        assert np.abs(se3.inv(T) @ T - np.eye(4)).max() < 1e-12
        p = RNG.normal(size=(5, 3)) * 30
        assert np.abs(se3.apply(se3.inv(T), se3.apply(T, p)) - p).max() < 1e-10


def test_directions_ignore_translation():
    T = se3.make(se3.exp_so3(np.array([0.3, -0.2, 1.0])), np.array([100.0, 200, 5]))
    d = RNG.normal(size=(10, 3))
    assert np.abs(se3.apply_dir(T, d) - (se3.apply(T, d) - se3.apply(T, np.zeros(3)))).max() < 1e-12


def test_slerp_matches_scipy_and_is_exact_for_constant_rate():
    w = np.array([0.4, -1.1, 0.7])
    for s in np.linspace(0, 1, 11):
        q = se3.slerp(se3.rot_to_quat(np.eye(3)), se3.rot_to_quat(se3.exp_so3(w)), s)
        assert np.abs(se3.quat_to_rot(q) - se3.exp_so3(s * w)).max() < 1e-12
    for q0, q1 in zip(rand_quat(100), rand_quat(100)):
        ref = Slerp([0, 1], Rotation.from_quat([q0, q1]))([0.3]).as_matrix()[0]
        assert np.abs(se3.quat_to_rot(se3.slerp(q0, q1, 0.3)) - ref).max() < 1e-9


def test_point_jacobian_against_finite_differences():
    for q, t, p in zip(rand_quat(100), RNG.normal(size=(100, 3)), RNG.normal(size=(100, 3)) * 20):
        T = se3.make(se3.quat_to_rot(q), t); J = se3.point_jacobian(T, p); h = 1e-6
        Jn = np.stack([(se3.apply(T @ se3.exp_se3(h * e), p) - se3.apply(T @ se3.exp_se3(-h * e), p)) / (2 * h) for e in np.eye(6)], 1)
        assert np.abs(J - Jn).max() < 1e-6 * (1 + np.abs(p).max())


def test_adjoint_moves_a_change_from_the_right_to_the_left():
    T = se3.make(np.eye(3), [40.0, 0, 0]); turn = np.r_[np.zeros(5), np.radians(0.1)]      # 40 m from the origin, 0.1 deg to the left
    assert np.abs(se3.adjoint(T) @ turn - [0, -40 * np.radians(0.1), 0, 0, 0, np.radians(0.1)]).max() < 1e-15
    for q, t, xi in zip(rand_quat(100), RNG.normal(size=(100, 3)) * 10, RNG.normal(size=(100, 6))):
        T = se3.make(se3.quat_to_rot(q), t)
        assert np.abs(se3.exp_se3(se3.adjoint(T) @ xi) @ T - T @ se3.exp_se3(xi)).max() < 1e-11


def test_exp_se3_against_the_matrix_exponential():
    from scipy.linalg import expm
    for xi in RNG.normal(size=(200, 6)):
        M = np.zeros((4, 4)); M[:3, :3] = np.cross(np.eye(3), xi[3:]); M[:3, 3] = xi[:3]      # no function of se3 used
        assert np.abs(expm(M) - se3.exp_se3(xi)).max() < 1e-12


def test_slerp_between_close_poses_of_opposite_sign():
    q0, q1 = np.array([0, 0, 0, 1.0]), -Rotation.from_rotvec([0, 0, np.radians(1)]).as_quat()
    for s in (0.25, 0.5, 0.75):
        assert abs(np.degrees(Rotation.from_quat(se3.slerp(q0, q1, s)).magnitude()) - s) < 1e-9


def test_quaternions_in_bulk_and_an_unknown_order():
    q = rand_quat(20); assert np.abs(se3.quat_to_rot(q) - np.array([se3.quat_to_rot(x) for x in q])).max() < 1e-15
    try:
        se3.quat_to_rot(q, "xyz")
    except ValueError:
        return
    raise AssertionError("an unknown order was accepted")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
