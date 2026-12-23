MUTANTS = {
    "marching-squares": {
        "ends in the middle of the sides": [("w = D[p] / (D[p] - D[q])", "w = 0.5")],
        "always cuts off a and c": [("if (saddle >= 0) == (a >= 0):", "if False:")],
        "always cuts off b and d": [("if (saddle >= 0) == (a >= 0):", "if True:")],
        "mean of the corners for the saddle": [("(a * c - b * d) / (a + c - b - d)", "(a + b + c + d) / 4")],
        "denominator of the saddle forgotten": [("(a * c - b * d) / (a + c - b - d)", "a * c - b * d")],
        "interpolates from the wrong end": [("w = D[p] / (D[p] - D[q])", "w = D[q] / (D[q] - D[p])")],
        "one seen corner is enough": [("whole & (n_plus > 0)", "(seen[:-1, :-1] | seen[1:, 1:]) & (n_plus > 0)")],
        "only one of the two segments": [("out += [[end[0], end[1]], [end[2], end[3]]]", "out += [[end[0], end[1]]]")],
        "forgets the size of a cell": [("h * (s + w * (e - s))", "s + w * (e - s)")],
    },
    "same-to-the-last-bit": {
        "+= with repeated voxels": [
            ('np.add.at(store["S"], i, np.rint(np.asarray(d) / UNIT).astype(np.int64))', 'store["S"][i] += np.rint(np.asarray(d) / UNIT).astype(np.int64)'),
            ('np.add.at(store["W"], i, 1)', 'store["W"][i] += 1')],
        "sum in float64": [("np.zeros(n, np.int64)", "np.zeros(n)"), ("np.rint(np.asarray(d) / UNIT).astype(np.int64)", "np.asarray(d) / UNIT")],
        "sum in float32": [("np.zeros(n, np.int64)", "np.zeros(n, np.float32)"), ("np.rint(np.asarray(d) / UNIT).astype(np.int64)", "(np.asarray(d) / UNIT).astype(np.float32)")],
        "sum in 32-bit integers": [("np.zeros(n, np.int64)", "np.zeros(n, np.int32)"), (".astype(np.int64)", ".astype(np.int32)")],
        "digits cut off": [("np.rint(np.asarray(d) / UNIT)", "(np.asarray(d) / UNIT)")],
        "a unit of a millimetre": [("UNIT = 1e-6", "UNIT = 1e-3")],
        "zero for a voxel without readings": [("np.nan)", "0.0)")],
        "running mean in float32": """import numpy as np
def new(n):
    return {"D": np.zeros(n, np.float32), "W": np.zeros(n, np.int32)}
def add(store, i, d):
    n = len(store["D"])
    w = np.bincount(i, minlength=n)
    s = np.bincount(i, d, n)
    m = w > 0
    store["W"] += w.astype(np.int32)
    store["D"][m] += (s[m] - w[m] * store["D"][m]) / store["W"][m]
def mean(store):
    return np.where(store["W"] > 0, store["D"].astype(float), np.nan)
""",
    },
    "block-table": {
        "keys are not compared": [("todo = todo[place[i] != k]", "todo = todo[:0]")],
        "nobody reads back": [
            ("todo = todo[place[i] != k]  # read back: who has not found itself", "todo = todo[~(empty | (before == k))]"),
            ("        empty = place[i] == -1\n", "        before = place[i]\n        empty = before == -1\n")],
        "numbers are lost when the table grows": [("number[claim(key, table[\"key\"][old])] = table[\"number\"][old]", "claim(key, table[\"key\"][old])")],
        "every occurrence of a new key gets a number": [("fresh = np.unique(at[table[\"number\"][at] == -1])", "fresh = at[table[\"number\"][at] == -1]")],
        "the place is used as the number": [("return table[\"number\"][at]", "return at")],
        "the search does not wrap round": [("at[todo] = (at[todo] + 1) % len(place)", "at[todo] = at[todo] + 1")],
        "a table so large that it is almost empty": [("size *= 2", "size *= 64")],
    },
}
