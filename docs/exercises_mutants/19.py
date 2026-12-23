MUTANTS = {
    "live-mesh": {
        "only the blocks that were written to": [("cubes = np.asarray(k)[:, None] - down.reshape(8, 3)", "cubes = np.asarray(k)[:, None]")],
        "the upper neighbours instead of the lower": [("[:, None] - down", "[:, None] + down")],
        "every neighbour of a block": """import numpy as np
def stale(k, B=8):
    near = np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij"), -1).reshape(-1, 3)
    return np.unique((np.floor_divide(k, B)[:, None] + near).reshape(-1, 3), axis=0)
def refresh(pieces, k, extract, B=8):
    blocks = stale(k, B)
    for b in map(tuple, blocks.tolist()):
        m = extract(b)
        pieces.pop(b, None)
        if len(m):
            pieces[b] = m
    return len(blocks)
""",
        "rounds towards zero": [("np.floor_divide(cubes, B)", "np.trunc(cubes / B).astype(int)")],
        "blocks several times": [("np.unique(np.floor_divide(cubes, B).reshape(-1, 3), axis=0)", "np.floor_divide(cubes, B).reshape(-1, 3)")],
        "empty pieces stay as they were": [("pieces.pop(block, None)", "pass")],
        "extracts the whole map every time": [("blocks = stale(k, B)", "blocks = np.unique(np.r_[stale(k, B), np.argwhere(np.ones((8, 8, 4)))], axis=0)")],
    },
    "weight-from-requirement": {
        "eight independent voxels": [("** 4", "** 8")],
        "a single voxel": [("** 4", "** 1")],
        "more than the weight": [("poisson.sf(w - 1, mean)", "poisson.sf(w, mean)")],
        "the mean count is the threshold": [("return int(np.flatnonzero(meshed >= share)[-1])", "return int(mean)")],
        "one sweep per second": [("* seconds * rate", "* seconds")],
        "the smallest weight that fails": [("[-1])", "[-1]) + 1")],
    },
    "fewer-calls": {
        "the same limit at every range": [("np.linalg.norm(p - o, axis=1)).tolist()", "np.full(len(o), 3.0)).tolist()")],
        "the last range decides": [("least = min(nearest, limit[i])", "least = limit[i]")],
        "origin of the first return": [("origin.append([(s + t) / 2 for s, t in zip(low, high)])\n        low", "origin.append(list(low))\n        low")],
        "whole diagonal within the limit": [("wide <= 4 * least**2", "wide <= least**2")],
        "twice the limit": [("wide <= 4 * least**2", "wide <= 16 * least**2")],
        "one origin per return": """import numpy as np
def bundles(o, p, band, slip):
    return np.arange(len(o)), o.copy()
""",
        "one origin for everything": """import numpy as np
def bundles(o, p, band, slip):
    return np.zeros(len(o), int), (o.min(0) + o.max(0))[None] / 2
""",
        "the last run has no origin": [("    origin.append([(s + t) / 2 for s, t in zip(low, high)])\n    return", "    return")],
    },
}
