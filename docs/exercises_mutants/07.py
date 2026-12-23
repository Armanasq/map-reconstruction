"""Mistakes that the tests of Chapter 7's programming exercises have to catch (docs/tools/check_exercises.py)."""
_HEAD = '''import numpy as np
def theta_d(t, k):
    s = t * t
    return t * (1 + s * (k[0] + s * (k[1] + s * (k[2] + s * k[3]))))
def slope(t, k):
    s = t * t
    return 1 + s * (3 * k[0] + s * (5 * k[1] + s * (7 * k[2] + s * 9 * k[3])))
'''
MUTANTS = {
    "invert-lens": {
        "plain Newton from theta_d": _HEAD + '''
def angle_of(td, k):
    t = np.array(td, float)
    with np.errstate(all="ignore"):
        for _ in range(60):
            t = t - (theta_d(t, k) - td) / slope(t, k)
        return np.where((np.abs(theta_d(t, k) - td) < 1e-9) & (t >= 0) & (t <= np.pi), t, np.nan)
''',
        "takes the last turning point": [("np.sqrt(r.min())", "np.sqrt(r.max())")],
        "forgets that the root is a square": [("min(np.sqrt(r.min()), np.pi)", "min(r.min(), np.pi)")],
        "no NaN beyond the branch": [("np.where((td >= 0) & (td <= theta_d(end, k)), t, np.nan)", "t")],
        "not limited to a half turn": [("if len(r) else np.pi", "if len(r) else 10.0")],
        "stops after three steps": [("range(60)", "range(3)")],
        "bisects too few times": [("t = np.where(good, step, (low + high) / 2)", "t = (low + high) / 2"), ("range(60)", "range(20)")],
    },
    "remap-table": {
        "column and row fractions exchanged": [("index, s, t = table", "index, t, s = table")],
        "last column refused": [("(uv[:, 0] <= w - 1)", "(uv[:, 0] < w - 1)")],
        "last row and column without a neighbour": [("np.minimum(p.astype(np.int32), [w - 2, h - 2])", "p.astype(np.int32)")],
        "outside clamped to the border": [("np.where(inside[:, None], uv, 0)", "np.clip(np.nan_to_num(uv), 0, [w - 1, h - 1])"), ("np.where(inside, corner[:, 1] * w + corner[:, 0], -1)", "corner[:, 1] * w + corner[:, 0]")],
        "fractions in 8 bits": [("ONE = 65535", "ONE = 255"), ("np.uint16", "np.uint8")],
        "fractions kept as doubles": [("np.rint((p - corner) * ONE).astype(np.uint16)", "(p - corner) * ONE")],
        "sums in the image's own type": [("s * flat[i + 1]\n", "s * flat[i + 1]\n    top = top.astype(image.dtype)\n")],
        "stride of the height": [("w = image.shape[1]", "w = image.shape[0]"), ("flat[i + w]", "flat[(i + w) % len(flat)]"), ("flat[i + w + 1]", "flat[(i + w + 1) % len(flat)]")],
    },
    "lens-covariance": {
        "shifts taken as known": [("    size = np", "    J = J[:, : G.shape[1]]\n    size = np")],
        "inverts the normal matrix": '''import numpy as np
def radius_error(J, G, sigma):
    C = np.linalg.pinv(J.T @ J)[: G.shape[1], : G.shape[1]]
    return sigma * np.sqrt(np.abs(np.einsum("qi,ij,qj->q", G, C, G)))
''',
        "variance returned": [("return sigma * np.linalg.norm(z, axis=0)", "return (sigma * np.linalg.norm(z, axis=0)) ** 2")],
        "solves with R instead of its transpose": [(', trans="T"', "")],
        "only the diagonal of the covariance": '''import numpy as np
def radius_error(J, G, sigma):
    size = np.linalg.norm(J, axis=0)
    C = np.linalg.inv((J / size).T @ (J / size))
    c = G.shape[1]
    return sigma * np.sqrt((G / size[:c]) ** 2 @ np.diag(C)[:c])
''',
        "columns scaled but the predictions not": [("G / size[: G.shape[1]]", "G")],
        "residual in place of the covariance": '''import numpy as np
def radius_error(J, G, sigma):
    return np.full(len(G), sigma)
''',
    },
}
