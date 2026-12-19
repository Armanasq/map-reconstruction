"""Point-to-plane ICP in NumPy, small enough to read in one sitting (Chapter 27.2).

The lab itself registers with Open3D; this module is the version the text derives and exercise.py asks the reader to
write. tests/test_ch27.py checks it against Open3D's point-to-plane on the same input.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def kabsch(P, Q):
    """R, t minimising sum |R p_i + t - q_i|^2 for corresponding rows of P and Q (Arun et al. 1987).  # eq-kabsch"""
    p, q = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - p).T @ (Q - q))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])      # no reflection for flat clouds
    R = Vt.T @ D @ U.T
    return R, q - R @ p


def p2l_step(S, Q, N):
    """One Gauss-Newton step of point-to-plane ICP for matched rows: source points S (already moved by the current
    estimate), target points Q and target normals N. Returns the 4x4 increment to apply on the left.  # eq-p2l-step
    Residual r_i = (s_i - q_i) . n_i; under a small left rotation w and translation v, s_i -> s_i + w x s_i + v, so
    dr_i = (s_i x n_i) . w + n_i . v and the row of the Jacobian is (s_i x n_i, n_i)."""
    r = np.einsum("ij,ij->i", S - Q, N)
    A = np.hstack([np.cross(S, N), N])
    x = np.linalg.solve(A.T @ A, -A.T @ r)
    T = np.eye(4); T[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix(); T[:3, 3] = x[3:]
    return T


def normals(Q, k=20):
    """Unit normals from the smallest eigenvector of each point's k-neighbour covariance (orientation arbitrary)."""
    _, idx = cKDTree(Q).query(Q, k)
    X = Q[idx] - Q[idx].mean(1, keepdims=True)
    return np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))[1][:, :, 0]


def icp_p2l(src, tgt, T0=np.eye(4), iters=60, maxd=1.0, tol=1e-6, step=p2l_step):
    """Register src to tgt from T0: nearest target point within maxd, one p2l step, repeat until the step is below tol."""
    tree, N, T = cKDTree(tgt), normals(tgt), T0.copy()
    for it in range(iters):
        S = src @ T[:3, :3].T + T[:3, 3]
        d, j = tree.query(S, distance_upper_bound=maxd)
        ok = np.isfinite(d)
        dT = step(S[ok], tgt[j[ok]], N[j[ok]])
        T = dT @ T
        if np.linalg.norm(Rotation.from_matrix(dT[:3, :3]).as_rotvec()) + np.linalg.norm(dT[:3, 3]) < tol:
            break
    return T, it + 1
