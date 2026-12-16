"""Cause test for the first full run of vdb.py, which stopped with BadZipFile in the export: workers forked from one
process share its open archive and its file offset. Reads 80 sweeps serially, with a pool that shares the parent's
handle, and with a pool whose workers open the archive themselves (labs.ch15.accumulate.init), and counts the sweeps
that differ from the serial read. First result: shared handle 71 of 80 (all 71 errors), own handle 0 of 80.

    python -m labs.ch19.diag_race
"""
import hashlib
from multiprocessing import Pool
import numpy as np
import labs.ch15.accumulate as A


def digest(i):
    try:
        return hashlib.md5(A.SW[int(i)].tobytes()).hexdigest()
    except Exception as e:                                                   # a failed read is a result here
        return "ERR " + type(e).__name__


def main():
    A.init(); idx = np.linspace(1000, len(A.SW.t) - 1000, 80).astype(int); serial = [digest(i) for i in idx]
    with Pool(16) as p:
        shared = p.map(digest, idx, chunksize=5)
    with Pool(16, initializer=A.init) as p:
        own = p.map(digest, idx, chunksize=5)
    for name, r in (("shared handle", shared), ("own handle", own)):
        print(name, "differ", sum(a != b for a, b in zip(serial, r)), "errors", sum(x.startswith("ERR") for x in r))


if __name__ == "__main__":
    main()
