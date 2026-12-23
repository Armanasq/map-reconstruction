MUTANTS = {
    "chords": {
        "voxels touched at an edge are kept": [("keep = piece > 1e-9", "keep = piece >= 0")],
        "rounds towards zero": [("np.floor(middle[keep] / size).astype(np.int64)", "(middle[keep] / size).astype(np.int64)")],
        "axes the beam does not move along are not left out": [("if d[a] != 0:", "if True:")],
        "the last piece is lost": [("np.array([0.0, 1.0])", "np.array([0.0])"), ("np.ceil(high / size) + 1)", "np.ceil(high / size))")],
        "lengths as a share of the beam": [("np.diff(t) * L", "np.diff(t)")],
        "index of the beginning of a piece": [("(t[:-1] + t[1:]) / 2", "t[:-1]")],
        "samples every half voxel": """import numpy as np
def chords(o, p, size):
    o, p = np.asarray(o, float), np.asarray(p, float)
    L = np.linalg.norm(p - o)
    if L == 0:
        return np.zeros((0, 3), int), np.zeros(0)
    n = int(np.ceil(2 * L / size))
    x = o + (np.arange(n) + 0.5)[:, None] / n * (p - o)
    k, first, count = np.unique(np.floor(x / size).astype(int), axis=0, return_index=True, return_counts=True)
    i = np.argsort(first)
    return k[i], count[i] * L / n
""",
    },
    "merge-in-time": {
        "limits of the second part only": [("apply(g, f[1]), apply(g, f[2])", "g[1], g[2]")],
        "limits shifted but not clamped": [("apply(g, f[1]), apply(g, f[2])", "f[1] + g[0], f[2] + g[0]")],
        "upper limit not held above the lower": [("apply(g, f[2])", "np.minimum(f[2] + g[0], g[2])")],
        "parts joined in the wrong order": [("return f[0] + g[0], apply(g, f[1]), apply(g, f[2])", "return f[0] + g[0], apply(f, g[1]), apply(f, g[2])")],
        "the shift is clamped too": [("f[0] + g[0], apply", "np.clip(f[0] + g[0], -2.0, 3.511), apply")],
        "the clamp acts once at the end": [("then(f, (v, np.full(n, a), np.full(n, b)))", "f[0] + v, np.full(n, a), np.full(n, b)")],
    },
    "stop-before": {
        "the same margin at every slant": [("height / np.maximum(fall, 1e-9)", "height")],
        "one cell for every direction of the normal": [("size * np.abs(normal).sum(1)", "size * np.ones(len(o))")],
        "half a cell": [("height = size", "height = size / 2")],
        "sign of the normal taken seriously": [("fall = np.abs(np.einsum(\"ij,ij->i\", u, normal))", "fall = -np.einsum(\"ij,ij->i\", u, normal)")],
        "always the diagonal of the cell": [("size * np.abs(normal).sum(1)", "size * np.sqrt(3) * np.ones(len(o))")],
        "goes back beyond the origin": [("np.maximum(length - height / np.maximum(fall, 1e-9), 0)", "length - height / np.maximum(fall, 1e-9)")],
    },
}
