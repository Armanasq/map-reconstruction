import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from common import *
import matching as _m
TITLE = "Build bench: ICP that measures across the wall"
INTRO = "Same sweeps, same loop, a different residual. Six steps: a normal, a residual, its derivative, a test of the derivative, a step, and the loop."
FILE = "recon3d/register.py"; NEEDS = ["numpy", "scipy"]
SETUP = _m.SETUP + '''def transform(T, P):
    return P @ T[:3, :3].T + T[:3, 3]
def exp(x):
    T = np.eye(4); T[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix(); T[:3, 3] = x[3:]
    return T
tree = cKDTree(target)
def all_normals(Q, k=20):
    _, idx = cKDTree(Q).query(Q, k)
    X = Q[idx] - Q[idx].mean(axis=1, keepdims=True)
    return np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))[1][:, :, 0]
N = all_normals(target); T = np.eye(4)
'''
IMP = KABSCH.replace("import numpy as np\n", "import numpy as np\nfrom scipy.spatial import cKDTree\nfrom scipy.spatial.transform import Rotation\n", 1)
F0 = IMP + _m.TR[len(KABSCH):]
F1 = F0 + '\n\ndef normals(Q, k=20):\n    """A unit normal for each point of Q from its k nearest neighbours; the sign is arbitrary."""\n    _, idx = cKDTree(Q).query(Q, k)\n    X = Q[idx] - Q[idx].mean(axis=1, keepdims=True)\n    return np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))[1][:, :, 0]\n'
F2 = F1 + '\n\ndef exp(x):\n    """The 4 x 4 motion of a small step x = (rotation vector, translation)."""\n    T = np.eye(4)\n    T[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()\n    T[:3, 3] = x[3:]\n    return T\n\n\ndef plane_system(S, Q, N):\n    """Residuals r (n,) and Jacobian A (n, 6) of the point-to-plane cost for a step applied on the left of the pose."""\n    r = np.sum((S - Q) * N, axis=1)\n    A = np.hstack([np.cross(S, N), N])\n    return r, A\n'
F3 = F2 + '\n\ndef difference(A, B):\n    """How far pose B is from pose A: (metres, degrees)."""\n    D = np.linalg.inv(A) @ B\n    return float(np.linalg.norm(D[:3, 3])), float(np.degrees(np.linalg.norm(Rotation.from_matrix(D[:3, :3]).as_rotvec())))\n'
M = "S = transform(T, source)\nd, j = tree.query(S, distance_upper_bound=1.0); ok = np.isfinite(d)\nSm, Qm, Nm = S[ok], target[j[ok]], N[j[ok]]        # matched: points, partners, their normals\n"
STEPS = [
 dict(title="One normal", say="<p>Take the 20 target points around row 4000. Centre them, form the 3 × 3 scatter matrix, and ask for its eigenvectors. The normal is the direction in which the patch is thinnest.</p>",
  start="near = target[tree.query(target[4000], k=20)[1]]\nX = near - near.mean(axis=0)\nw, V = np.linalg.eigh(X.T @ X)            # eigenvalues from small to large\nn = ...", solution="near = target[tree.query(target[4000], k=20)[1]]\nX = near - near.mean(axis=0)\nw, V = np.linalg.eigh(X.T @ X)            # eigenvalues from small to large\nn = V[:, 0]", look=["w", "V", "n"],
  checks=[("np.shape(n) == (3,) and np.isclose(abs(n @ V[:, 0]), 1)", "n should be the unit vector that belongs to the smallest eigenvalue.")],
  hints=[("np.shape(n) == (3,) and np.allclose(n, V[0])", "That is the first row. <code>eigh</code> puts the eigenvectors in the columns."), ("np.shape(n) == (3,) and np.allclose(n, V[:, 2])", "That is the direction in which the patch is longest. The eigenvalues are sorted from small to large.")],
  wrong=[("near = target[tree.query(target[4000], k=20)[1]]\nX = near - near.mean(axis=0)\nw, V = np.linalg.eigh(X.T @ X)\nn = V[0]", "first row"), ("near = target[tree.query(target[4000], k=20)[1]]\nX = near - near.mean(axis=0)\nw, V = np.linalg.eigh(X.T @ X)\nn = V[:, 2]", "longest")],
  show="print('extent along the three axes (cm):', (np.sqrt(w / 20) * 100).round(1))", done="Your three lines for every target point at once are the function <code>normals</code>, now in the file. The page above explains its <code>einsum</code>.", file=F1),
 dict(title="Measure across, not along", say="<p>For each matched pair take the gap \\(\\mathbf s - \\mathbf q\\) and keep only its part along the partner's normal, \\(r = (\\mathbf s - \\mathbf q)\\cdot\\mathbf n\\): one number per pair.</p>",
  start=M + "r = np.sum(..., axis=...)", solution=M + "r = np.sum((Sm - Qm) * Nm, axis=1)", look=["r"],
  checks=[("np.shape(r) == (len(Sm),)", "One residual per pair is needed."), ("np.allclose(r, np.sum((Sm - Qm) * Nm, axis=1))", "Multiply the gap by the normal, entry by entry, and add the three products.")],
  hints=[("np.shape(r) == (3,)", "Three numbers: the sum ran over the points. Add over the coordinates, <code>axis=1</code>."), ("np.shape(r) == (len(Sm),) and np.allclose(r, np.sum(Sm - Qm, axis=1))", "The normal is missing. This only adds up x, y and z.")],
  wrong=[(M + "r = np.sum((Sm - Qm) * Nm, axis=0)", "Three numbers"), (M + "r = np.sum(Sm - Qm, axis=1)", "normal is missing")],
  show="def gaps(T, name):\n    S_ = transform(T, source); d_, j_ = tree.query(S_, distance_upper_bound=1.0); k = np.isfinite(d_)\n    across = np.abs(np.sum((S_[k] - target[j_[k]]) * N[j_[k]], axis=1))\n    print(f'{name}: median gap to the partner {np.median(d_[k]) * 100:4.1f} cm, across the surface {np.median(across) * 100:4.1f} cm')\ngaps(T, 'at the start  ')\ngaps(T_true, 'at the answer ')", done="Look at the second line. With the pose correct, points still lie 20 cm from their partners, and only 2 cm of that is across the surface. The rest is the spacing of the samples, and the first version spent its effort on it."),
 dict(title="How does it change when the pose moves?", say="<p>The derivation gave one row of six per pair: \\((\\mathbf s\\times\\mathbf n,\\ \\mathbf n)\\), first the rotation, then the translation. Write all rows at once.</p>",
  start="A = np.hstack([np.cross(..., ...), ...])", solution="A = np.hstack([np.cross(Sm, Nm), Nm])", look=["A"],
  checks=[("np.shape(A) == (len(Sm), 6)", "One row per pair, six columns."), ("np.allclose(A, np.hstack([np.cross(Sm, Nm), Nm]))", "The shape is right, the entries are not. Three columns come from the cross product and three are the normal.")],
  hints=[("np.shape(A) == (len(Sm), 6) and np.allclose(A, np.hstack([np.cross(Nm, Sm), Nm]))", "The cross product changes its sign when its factors are swapped. Every rotation would be corrected in the wrong direction."), ("np.shape(A) == (len(Sm), 6) and np.allclose(A, np.hstack([np.cross(Qm, Nm), Nm]))", "Close: this uses the partner instead of the point that moves. The step moves S.")],
  wrong=[("A = np.hstack([np.cross(Nm, Sm), Nm])", "changes its sign"), ("A = np.hstack([np.cross(Qm, Nm), Nm])", "point that moves")],
  show="with np.printoptions(suppress=True):\n    print(A[:3].round(2))", done="The first three columns are metres, a lever arm: a point far away feels a small turn strongly. The last three have no unit."),
 dict(title="Do not trust it, test it", say="<p>A derivative can be tested without knowing the right formula. Nudge the pose a little in each of the six directions, both ways, and see how the residuals really change. Fill in the difference quotient.</p>",
  start="h, numeric = 1e-6, np.zeros_like(A)\nfor c in range(6):\n    e = np.zeros(6); e[c] = h\n    plus = np.sum((transform(exp(e), Sm) - Qm) * Nm, axis=1)\n    minus = np.sum((transform(exp(-e), Sm) - Qm) * Nm, axis=1)\n    numeric[:, c] = ...", solution="h, numeric = 1e-6, np.zeros_like(A)\nfor c in range(6):\n    e = np.zeros(6); e[c] = h\n    plus = np.sum((transform(exp(e), Sm) - Qm) * Nm, axis=1)\n    minus = np.sum((transform(exp(-e), Sm) - Qm) * Nm, axis=1)\n    numeric[:, c] = (plus - minus) / (2 * h)", look=["numeric"],
  checks=[("np.abs(numeric - A).max() < 1e-6", "The two should agree to a few parts in a billion.")], hints=[("np.abs(numeric / 2 - A).max() < 1e-6", "Twice too large: from minus to plus the pose moved by 2h, not h."), ("np.abs(numeric / (2 * h) - A).max() < 1e-6", "This is the change, not the rate of change. Divide by how far the pose moved.")],
  wrong=[("h, numeric = 1e-6, np.zeros_like(A)\nfor c in range(6):\n    e = np.zeros(6); e[c] = h\n    plus = np.sum((transform(exp(e), Sm) - Qm) * Nm, axis=1)\n    minus = np.sum((transform(exp(-e), Sm) - Qm) * Nm, axis=1)\n    numeric[:, c] = (plus - minus) / h", "Twice too large")],
  show="print(f'largest difference between formula and experiment: {np.abs(numeric - A).max():.1e}')\nprint(f'with the cross product swapped it would be:           {np.abs(numeric - np.hstack([np.cross(Nm, Sm), Nm])).max():.1e}')", done="This test takes six lines, works for any derivative you will ever write, and finds the swapped sign at once. Keep it.", file=F2),
 dict(title="One step", say="<p>The step \\(\\mathbf x\\) that makes \\(\\lVert A\\mathbf x + \\mathbf r\\rVert^2\\) smallest solves \\(A^\\top A\\,\\mathbf x = -A^\\top\\mathbf r\\).</p>",
  start="x = np.linalg.solve(..., ...)", solution="x = np.linalg.solve(A.T @ A, -A.T @ r)", look=["x"],
  checks=[("np.shape(x) == (6,) and np.allclose(x, np.linalg.solve(A.T @ A, -A.T @ r))", "Left the 6 x 6 matrix, right the six numbers of −Aᵀr.")], hints=[("np.shape(x) == (6,) and np.allclose(x, -np.linalg.solve(A.T @ A, -A.T @ r))", "Right size, wrong direction: this step makes the residuals larger. Mind the minus sign.")],
  wrong=[("x = np.linalg.solve(A.T @ A, A.T @ r)", "wrong direction")],
  show="print('turn (deg):', np.degrees(x[:3]).round(2), ' shift (m):', x[3:].round(3))\nprint('before: %.3f m, %.2f deg' % error(T))\nprint('after:  %.3f m, %.2f deg' % error(exp(x) @ T))", done="Compare with the first version: its first step moved the pose the wrong way. This one already removes more than a quarter of the error."),
 dict(title="The loop again", say="<p>Move, match, build <code>r</code> and <code>A</code>, solve, combine. Twelve rounds are plenty. Predict where it ends.</p>", ask=("The first version ended 10 cm from the answer after 40 rounds. And this one, after 12?", ["also about 10 cm", "about 3 cm", "about 1 cm"], 2, "0.8 cm. That is below the 1 to 2 cm to which the reference itself is known, so this answer sheet can no longer grade it."),
  start="T = np.eye(4)\nfor it in range(12):\n    S = transform(T, source)\n    d, j = tree.query(S, distance_upper_bound=1.0); ok = np.isfinite(d)\n    Sm, Qm, Nm = S[ok], target[j[ok]], N[j[ok]]\n    r = ...\n    A = ...\n    x = ...\n    T = ...\n    print(f'{it + 1:3d}: %.3f m, %.2f deg from the answer' % error(T))",
  solution="T = np.eye(4)\nfor it in range(12):\n    S = transform(T, source)\n    d, j = tree.query(S, distance_upper_bound=1.0); ok = np.isfinite(d)\n    Sm, Qm, Nm = S[ok], target[j[ok]], N[j[ok]]\n    r = np.sum((Sm - Qm) * Nm, axis=1)\n    A = np.hstack([np.cross(Sm, Nm), Nm])\n    x = np.linalg.solve(A.T @ A, -A.T @ r)\n    T = exp(x) @ T\n    print(f'{it + 1:3d}: %.3f m, %.2f deg from the answer' % error(T))", look=["T"], draw="scene(T)",
  checks=[("error(T)[0] < 0.02 and error(T)[1] < 0.3", "It should end about 1 cm from the answer.")], hints=[("np.allclose(T, np.eye(4))", "The pose never changed. Is the step combined with T?")], wrong=[("T = np.eye(4)\nfor it in range(12):\n    S = transform(T, source)\n    d, j = tree.query(S, distance_upper_bound=1.0); ok = np.isfinite(d)\n    T = T", "never changed")],
  done="The walls of the college lie on each other. You wrote every line of it.", file=F3),
]
