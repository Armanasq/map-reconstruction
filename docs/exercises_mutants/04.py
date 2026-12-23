"""Mistakes that the tests of Chapter 4's programming exercises have to catch (docs/tools/check_exercises.py)."""
MUTANTS = {
    "log-batch": {
        "arccos and division by sin": """import numpy as np
def log_so3(R):
    t = np.arccos(np.clip((np.einsum("nii->n", R) - 1) / 2, -1, 1))
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1) / 2
    s = np.sin(t)
    return v * np.where(s > 1e-12, t / np.where(s > 1e-12, s, 1), 1)[:, None]
""",
        "the library's scalar version in a loop": """import numpy as np
from recon3d.se3 import log_so3 as one
def log_so3(R):
    return np.array([one(r) for r in R])
""",
        "accurate, but one matrix at a time": [("def log_so3(R):", "def batch(R):"), ("(2 * np.arctan2(s, q[:, 3]) / safe)[:, None]",
            "(2 * np.arctan2(s, q[:, 3]) / safe)[:, None]\n\ndef log_so3(R):\n    return np.concatenate([batch(r[None]) for r in R])")],
        "always the row of w": [("np.einsum(\"nii->ni\", K).argmax(1)", "np.full(len(R), 3)")],
        "long way round": [("    q[q[:, 3] < 0] *= -1  # q and -q are one rotation; w >= 0 is the shorter way\n", "")],
        "arcsin for the half angle": [("2 * np.arctan2(s, q[:, 3])", "2 * np.arcsin(np.minimum(s, 1))")],
        "no guard at the identity": [("np.where(s > 0, s, 1.0)", "s")],
        "transposed": [("R[:, k, j] - R[:, j, k]", "R[:, j, k] - R[:, k, j]")],
    },
    "compose-cov": {
        "covariances just added": [("Ad @ S1 @ Ad.T + S2", "S1 + S2")],
        "adjoint of T2, not of its inverse": [("B = inv(T2)", "B = T2")],
        "no lever arm": [("skew(t) @ R]", "np.zeros((3, 3))]")],
        "lever arm on the wrong side": [("skew(t) @ R]", "R @ skew(t)]")],
        "rotation first": [("[[R, skew(t) @ R], [np.zeros((3, 3)), R]]", "[[R, np.zeros((3, 3))], [skew(t) @ R, R]]")],
        "the second error transported instead": [("Ad @ S1 @ Ad.T + S2", "S1 + Ad @ S2 @ Ad.T")],
        "sandwich the wrong way round": [("Ad @ S1 @ Ad.T", "Ad.T @ S1 @ Ad")],
    },
    "mean-rotation": {
        "mean of quaternions without a common sign": [("    M = R[0]\n", "    q = Rotation.from_matrix(R).as_quat().mean(0)\n    return Rotation.from_quat(q).as_matrix()\n")],
        "nearest rotation to the mean matrix": [("    M = R[0]\n", "    U, _, Vt = np.linalg.svd(R.mean(0))\n    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt\n")],
        "mean matrix as it is": [("    M = R[0]\n", "    return R.mean(0)\n")],
        "one step from the first measurement": [("range(50)", "range(1)")],
        "step on the wrong side": [("M @ Rotation.from_rotvec(d).as_matrix()", "Rotation.from_rotvec(d).as_matrix() @ M")],
        "differences on the left, step on the right": [("M.T @ R)", "R @ M.T)")],
    },
}
