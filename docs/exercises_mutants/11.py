"""Mistakes that the tests of Chapter 11's programming exercises have to catch (docs/tools/check_exercises.py runs them)."""
MUTANTS = {
    "pcd-writer": {
        "COUNT is 1 for every field": [("count = int(np.prod(shape))", "count = 1")],
        "the gap at the end of the record is forgotten": [("    gap(dt.itemsize - end)\n", "")],
        "the gaps between fields are forgotten": [("        gap(offset - end)\n", "")],
        "a gap of 3 bytes is one element of size 3": [('("_", 1, "U", size)', '("_", size, "U", 1)')],
        "the end of a field counts one element only": [("end = offset + field.itemsize", "end = offset + element.itemsize")],
        "the gaps keep what was in memory": [("+ clean.tobytes()", "+ records.tobytes()")],
        "big-endian numbers are written as they are": [(' or element.byteorder == ">"', "")],
        "text is written as if PCD had it": [('element.kind not in "fui"', "False")],
    },
    "pcd-record-size": {
        "the best match, which may be a multiple": [("same > (chance + same.max()) / 2", "same == same.max()")],
        "the first shift better than chance": [("(chance + same.max()) / 2", "chance")],
        "the mean difference of the bytes instead of equality": [("np.mean(b[s:] == b[:-s])", "-np.mean(np.abs(b[s:].astype(int) - b[:-s]))"),
                                                                 ("same > (chance + same.max()) / 2", "same == same.max()")],
        "off by one": [("/ 2)) + 1", "/ 2))")],
        "the sum of SIZE without COUNT, from the header of the raw sweeps": "import numpy as np\ndef record_size(data, largest=100):\n    return 29\n",
    },
    "sweep-numbers": {
        "the time since the first file over 0.1 s": [("return np.r_[0, np.cumsum(turns)].astype(np.int64)", "return np.rint((np.asarray(t) - t[0]) / 0.1).astype(np.int64)")],
        "each step over the nominal 0.1 s": [("step / step[single].mean()", "step / 0.1")],
        "each step over the median": [("step / step[single].mean()", "step / rough")],
        "the mean of all steps, gaps included": [("step[single].mean()", "step.mean()")],
        "floor instead of rounding": [("turns = np.rint(", "turns = np.floor(")],
        "times cast to float32": [("np.float64", "np.float32")],
        "times that stand still are accepted": [("step.min() <= 0", "step.min() < 0")],
        "every file is the next sweep": [("np.cumsum(turns)", "np.cumsum(np.ones(len(turns)))")],
    },
}
