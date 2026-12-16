"""Chapter 20: cause test for A1 (full run: the region's own returns 73,859,405 against Chapter 18's 73,859,403).

    python -W error -m labs.ch20.diag_a1 RUNS_DIR

Hypothesis: Chapter 16 placed each return in its 25 m square from its float64 coordinates and only then stored it as
float32; this chapter places it from the float32 value. A return within float32 rounding of a square edge can then
change square. Test: for every duplicate-free return of the export, compare the square from float64 with the square
from float32. If the hypothesis holds, the returns entering the region minus those leaving it is exactly +2, and
every one of them lies within 4e-6 m (half a float32 step at 50 m) of an outer edge of the region.
Result (16 Dec): 2 returns enter the region and none leave it, the farther 0.64 micrometres from an edge. The
hypothesis holds. A1 stays failed. The fusions are unaffected: a return counted as own here is halo in Chapter 18,
and both enter the same fusion, so R1 (triangles equal per square) passes exactly.
"""
import json, sys
from pathlib import Path
import numpy as np
import labs.ch16.surfaces as M
import labs.ch20.obs as O


def main(runs):
    chunks = Path(runs) / "ch20" / "obs" / "full" / "chunks"
    sqs = O.region(O.counts(chunks)); S = {tuple(map(int, q)) for q in sqs}
    enter, leave, edge = 0, 0, []
    for f in sorted(chunks.glob("*.npz")):
        z = np.load(f); P = z["P"][(z["F"] & 1) == 0, :2]
        t64 = np.floor(P.astype(np.float64) / M.TILE).astype(np.int64)
        t32 = np.floor(P.astype(np.float32).astype(np.float64) / M.TILE).astype(np.int64)
        d = np.nonzero(np.any(t64 != t32, 1))[0]
        for i in d:
            a, b = tuple(t64[i]) in S, tuple(t32[i]) in S
            enter += int(b and not a); leave += int(a and not b)
            if a != b:
                edge.append(float(np.min(np.abs(P[i].astype(np.float64) - np.round(P[i].astype(np.float64) / M.TILE) * M.TILE))))
    res = dict(dtype=str(np.load(sorted(chunks.glob("*.npz"))[0])["P"].dtype), enter=enter, leave=leave, net=enter - leave,
               max_edge_distance_m=max(edge) if edge else None)
    res["PASS"] = bool(res["net"] == 2 and edge and max(edge) <= 4e-6)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
