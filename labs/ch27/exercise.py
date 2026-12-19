"""Chapter 27, the reader's lab: write the two functions that carry point-to-plane ICP, then compare with the book.

    python labs/ch27/exercise.py              # your functions
    python labs/ch27/exercise.py --reference  # the course's functions (labs/ch27/icp.py); must print "all agree"

The first two rows need nothing but NumPy and SciPy. The third registers a real sweep of Keble College 04 to a moved,
noisy copy of itself, the K1 test of Section 27.6, and needs SPIRES_ROOT; without it the row reads "not run".
"""
import os, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.exercise import compare            # noqa: E402
from labs.ch27 import icp                       # noqa: E402


def kabsch(P, Q):
    """R (3x3) and t (3,) minimising sum |R p_i + t - q_i|^2 over corresponding rows of P and Q (Section 27.1)."""
    raise NotImplementedError("eq-kabsch: centre both sets, SVD of the 3x3 cross-covariance, fix the determinant")


def p2l_step(S, Q, N):
    """One Gauss-Newton step for matched source points S, target points Q and target normals N (Section 27.2).
    Return the 4x4 increment that moves S towards the planes of Q."""
    raise NotImplementedError("eq-p2l-step: residual (s-q).n, Jacobian row (s x n, n), solve the normal equations")


def err(A, B):
    D = np.linalg.inv(A) @ B
    return np.linalg.norm(D[:3, 3]), np.degrees(np.linalg.norm(Rotation.from_matrix(D[:3, :3]).as_rotvec()))


def main(reference):
    K, step = (icp.kabsch, icp.p2l_step) if reference else (kabsch, p2l_step)
    rows = []
    # 1. the worked example of Section 27.1, done there by hand
    P = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0.]]); Q = np.array([[1, 1, 0], [1, 3, 0], [0, 1, 0.]])
    R, t = K(P, Q)
    rows += [("hand example: rotation about z (deg)", np.degrees(np.arctan2(R[1, 0], R[0, 0])), 90.0, 1e-9, "deg"),
             ("hand example: det R (no reflection)", np.linalg.det(R), 1.0, 1e-9, ""),
             ("hand example: |t - (1, 1, 0)|", np.linalg.norm(t - [1, 1, 0]), 0.0, 1e-9, "m")]
    # 2. a sweep against a moved copy (K1): book value is Open3D's point-to-plane, 0.53 mm and 0.0011 deg
    mine = (None, None)
    if os.environ.get("SPIRES_ROOT"):
        from labs.ch27 import register as RG
        RG._init(); p, _ = RG.sweep(len(RG._G["sw"]) // 2); rng = np.random.default_rng(27)
        Tk = np.eye(4); Tk[:3, :3] = Rotation.from_rotvec(np.radians(3) * np.array([.3, .2, .93]) / np.linalg.norm([.3, .2, .93])).as_matrix(); Tk[:3, 3] = [.24, -.15, .1]
        tgt = p + rng.normal(0, 0.01, p.shape); src = (p - Tk[:3, 3]) @ Tk[:3, :3] + rng.normal(0, 0.01, p.shape)
        src, tgt = (np.asarray(RG.cloud(x, RG.VOX).points) for x in (src, tgt))
        T, n = icp.icp_p2l(src, tgt, iters=60, maxd=1.0, step=step)
        mine = err(Tk, T); print(f"real sweep: {len(src)} source points, {n} iterations")
    rows += [("K1 real sweep: translation error (mm)", None if mine[0] is None else 1e3 * mine[0], 0.53, 9.5, "mm"),
             ("K1 real sweep: rotation error (deg)", mine[1], 0.0011, 0.099, "deg")]
    ok = compare(rows, "Chapter 27: your point-to-plane ICP against the book" + (" (reference functions)" if reference else ""))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main("--reference" in sys.argv)
