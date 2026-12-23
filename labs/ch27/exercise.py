"""Chapter 27, the reader's lab: write the two functions that carry point-to-plane ICP, then compare with the book.

    python labs/ch27/exercise.py              # your functions
    python labs/ch27/exercise.py --reference  # the course's functions; must print "all agree"

kabsch is the function of Section 27.1, as it stands in your recon3d/register.py. p2l_step puts three functions of Section 27.2
together, plane_system, the solution of the normal equations and exp.
The first three rows need nothing but NumPy and SciPy. The last two register a real sweep of Keble College 04 to a moved,
noisy copy of itself, the first requirement of Section 27.6, and need the dataset in data/spires, or in the
folder named by SPIRES_ROOT; without it they read "not run".
"""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d import register, spires            # noqa: E402
from recon3d.exercise import compare            # noqa: E402
from labs.ch27 import icp                       # noqa: E402


def kabsch(P, Q):
    """The 4x4 motion that takes the rows of P to the matching rows of Q with the least squared distance (Section 27.1)."""
    raise NotImplementedError("Section 27.1: centre both sets, SVD of the 3x3 matrix H, fix the determinant")


def p2l_step(S, Q, N):
    """One Gauss-Newton step for matched source points S, target points Q and target normals N (Section 27.2).
    Returns the 4x4 motion that moves S towards the planes of Q."""
    raise NotImplementedError("Section 27.2: residual (s-q).n, row (s x n, n), solve the normal equations, exp")


def err(A, B):
    D = np.linalg.inv(A) @ B
    return np.linalg.norm(D[:3, 3]), np.degrees(np.linalg.norm(Rotation.from_matrix(D[:3, :3]).as_rotvec()))


def hand_example(K):
    """Rows for the worked example of Section 27.1, done there by hand: a quarter turn about z and the shift (1, 1, 0)."""
    P = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0.]]); Q = np.array([[1, 1, 0], [1, 3, 0], [0, 1, 0.]])
    T = K(P, Q)
    if np.shape(T) != (4, 4):
        raise SystemExit("kabsch should return one 4 x 4 matrix, as in Section 27.1")
    return [("hand example: rotation about z (deg)", np.degrees(np.arctan2(T[1, 0], T[0, 0])), 90.0, 1e-9, "deg"),
            ("hand example: det R (no reflection)", np.linalg.det(T[:3, :3]), 1.0, 1e-9, ""),
            ("hand example: |t - (1, 1, 0)|", np.linalg.norm(T[:3, 3] - [1, 1, 0]), 0.0, 1e-9, "m")]


def main(reference):
    K, step = (register.kabsch, icp.p2l_step) if reference else (kabsch, p2l_step)
    rows = hand_example(K)
    # a sweep against a moved copy: the book's value is Open3D's point-to-plane, 0.53 mm and 0.0011 deg
    mine = (None, None)
    walk = spires.seq_dir("kb04")
    needed = walk / "raw/lidar-clouds.zip", walk / "processed/trajectory/gt-tum.txt"
    if not all(f.exists() for f in needed):
        print("The last two rows are not run. They need", " and ".join(str(f) for f in needed))
    else:
        from labs.ch27 import register as RG
        RG._init(); p, _ = RG.sweep(len(RG._G["sw"]) // 2); rng = np.random.default_rng(27)
        Tk = np.eye(4); Tk[:3, :3] = Rotation.from_rotvec(np.radians(3) * np.array([.3, .2, .93]) / np.linalg.norm([.3, .2, .93])).as_matrix(); Tk[:3, 3] = [.24, -.15, .1]
        tgt = p + rng.normal(0, 0.01, p.shape); src = (p - Tk[:3, 3]) @ Tk[:3, :3] + rng.normal(0, 0.01, p.shape)
        src, tgt = (np.asarray(RG.cloud(x, RG.VOX).points) for x in (src, tgt))
        T, n = icp.icp_p2l(src, tgt, iters=60, maxd=1.0, step=step)
        mine = err(Tk, T); print(f"real sweep: {len(src)} source points, {n} iterations")
    rows += [("moved copy of a sweep: translation error (mm)", None if mine[0] is None else 1e3 * mine[0], 0.53, 9.5, "mm"),
             ("moved copy of a sweep: rotation error (deg)", mine[1], 0.0011, 0.099, "deg")]
    ok = compare(rows, "Chapter 27: your point-to-plane ICP against the book" + (" (reference functions)" if reference else ""))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main("--reference" in sys.argv)
