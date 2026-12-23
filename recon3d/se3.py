"""Rotations and rigid transforms, written out so each formula can be read next to Chapter 4.

Conventions used everywhere in the course:
  quaternions are Hamilton (i j = k) and stored x, y, z, w (scalar last), the order of the TUM trajectory format and
  of SciPy. `quat_to_rot(q, order="wxyz")` reads scalar-first input explicitly; nothing guesses the order.
  A pose T_ab is a 4 x 4 matrix taking coordinates in frame b to frame a: x_a = T_ab x_b. Composition: T_ac = T_ab T_bc.
  Perturbations are on the right: T exp(xi), xi = (rho, phi), translation first. adjoint(T) turns one into the same change on
  the left: exp(adjoint(T) xi) T = T exp(xi).
"""
import numpy as np


def skew(v):
    """The matrix of the cross product: skew(v) @ p is np.cross(v, p)."""
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], float)


def quat_to_rot(q, order="xyzw"):
    """Rotation matrix of a quaternion (4,), or matrices (n, 3, 3) of quaternions (n, 4). order names how q is stored:
    'xyzw' (scalar last) or 'wxyz'."""
    q = np.asarray(q, float)
    q = q / (np.linalg.norm(q) if q.ndim == 1 else np.linalg.norm(q, axis=-1, keepdims=True))
    if order == "wxyz":
        q = q[..., [1, 2, 3, 0]]
    elif order != "xyzw":
        raise ValueError(f"order must be 'xyzw' or 'wxyz', not {order!r}")
    x, y, z, w = np.moveaxis(q, -1, 0)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return np.moveaxis(R, (0, 1), (-2, -1))


def rot_to_quat(R):
    """Rotation matrix to x, y, z, w with w >= 0 (Shepperd: divide by the largest of the four diagonal candidates)."""
    t = np.trace(R); c = np.array([R[0, 0], R[1, 1], R[2, 2], t]); i = int(np.argmax(c))
    if i == 3:
        w = np.sqrt(1 + t) / 2; q = np.array([(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w])
    else:
        j, k = (i + 1) % 3, (i + 2) % 3; v = np.zeros(3)
        v[i] = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) / 2
        v[j] = (R[j, i] + R[i, j]) / (4 * v[i]); v[k] = (R[k, i] + R[i, k]) / (4 * v[i])
        q = np.r_[v, (R[k, j] - R[j, k]) / (4 * v[i])]
    return q if q[3] >= 0 else -q


def qmul(a, b):
    """Hamilton product of two x, y, z, w quaternions: rotation by b, then by a."""
    av, aw, bv, bw = a[:3], a[3], b[:3], b[3]
    return np.r_[aw * bv + bw * av + np.cross(av, bv), aw * bw - av @ bv]


def exp_so3(phi):
    """The rotation matrix of the rotation vector phi (radians), Rodrigues' formula."""
    th = np.linalg.norm(phi); K = skew(phi)
    if th < 1e-8:
        return np.eye(3) + K + K @ K / 2
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K


def log_so3(R):
    """Rotation vector of R, angle in [0, pi]. Near pi the axis comes from the symmetric part, which stays accurate."""
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2      # sin(th) * axis
    if th < 1e-6:
        return v * (1 + th ** 2 / 6)
    if np.pi - th > 1e-3:
        return th / np.sin(th) * v
    B = ((R + R.T) / 2 - c * np.eye(3)) / (1 - c)                                    # symmetric part = c I + (1 - c) a a^T
    i = int(np.argmax(np.diag(B))); a = B[:, i] / np.sqrt(B[i, i])
    a /= np.linalg.norm(a)
    if a @ v < 0:
        a = -a
    return th * a


def left_jacobian(phi):
    """The mean of exp(s phi) over s from 0 to 1: what turning on the way does to a straight step."""
    th = np.linalg.norm(phi); K = skew(phi)
    if th < 1e-8:
        return np.eye(3) + K / 2
    return np.eye(3) + (1 - np.cos(th)) / th ** 2 * K + (th - np.sin(th)) / th ** 3 * K @ K


def exp_se3(xi):
    """xi = (rho, phi): 4 x 4 transform with rotation exp(phi) and translation J_l(phi) rho."""
    T = np.eye(4); T[:3, :3] = exp_so3(xi[3:]); T[:3, 3] = left_jacobian(xi[3:]) @ xi[:3]
    return T


def log_se3(T):
    phi = log_so3(T[:3, :3]); return np.r_[np.linalg.solve(left_jacobian(phi), T[:3, 3]), phi]


def make(R, t):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T


def inv(T):
    R, t = T[:3, :3], T[:3, 3]; return make(R.T, -R.T @ t)


def apply(T, p):
    """Points (N, 3) or (3,): rotate and translate."""
    return np.asarray(p) @ T[:3, :3].T + T[:3, 3]


def apply_dir(T, d):
    """Directions (normals, rays): rotate only."""
    return np.asarray(d) @ T[:3, :3].T


def adjoint(T):
    """The 6 x 6 matrix with exp(adjoint(T) xi) T = T exp(xi), translation first: a change in the body's axes, in the world's."""
    R, t = T[:3, :3], T[:3, 3]; return np.block([[R, skew(t) @ R], [np.zeros((3, 3)), R]])


def slerp(q0, q1, s):
    """Spherical interpolation of x, y, z, w quaternions, along the shorter arc, s in [0, 1]."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    if q0 @ q1 < 0:
        q1 = -q1
    om = np.arccos(np.clip(q0 @ q1, -1, 1))
    if om < 1e-10:
        return q0
    return (np.sin((1 - s) * om) * q0 + np.sin(s * om) * q1) / np.sin(om)


def point_jacobian(T, p):
    """d/d xi of T exp(xi) p at xi = 0, a 3 x 6 matrix (translation columns first)."""
    R = T[:3, :3]; return np.c_[R, -R @ skew(p)]


def point_cov(T, cov_xi, p):
    """First-order covariance of the world point T exp(xi) p for xi ~ N(0, cov_xi)."""
    J = point_jacobian(T, p); return J @ cov_xi @ J.T
