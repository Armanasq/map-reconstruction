# Chapter 20: run records

Programs: `labs/ch20/obs.py` (curves), `pairs.py` (paired differences), `attribution_fine.py` (causes of the off-survey returns).

## Checks, fixed before the first run except S3

| Check | Demand | Smoke | Full |
|---|---|---|---|
| S1 | plane with 1 cm noise, every k-th position for k = 32, 16, 8, 4: slope −0.5 ± 0.1 | **failed**, −0.606 | **failed**, −0.606 |
| S2 | reversed order of the sweeps: same mean to 1e-9 m, same triangles | pass | pass |
| A1 | returns of the region = 73,859,403 (Chapter 18), and each level = the sum of its sweeps | pass | **failed**, 73,859,405 |
| A2 | every return replaced by a walker became shorter, and some were replaced | pass | pass |
| R1 | the baseline gives Chapter 18's triangle count in each square | pass | pass |
| S3 | condition 1 without noise: at most 5 mm (median) from the survey (added before the second smoke run) | **failed**, 7.6 mm | **failed**, 6.85 mm |
| P1 | precision and recall recomputed from the blocks equal the lab's to 1e-12 | pass | pass |
| P2 | the baseline minus itself is 0 with a standard error of 0 | pass | pass |

S1, S3 and A1 stay failed.

- S1 (`diag_s1.py`): the law of a mean holds from k = 16 down, with the scaled error between 8.1 and 8.8 mm. At k = 32 a voxel has a median of 5 updates, noise adds zero crossings and the error is 22 % higher. Over k = 16 to 4 the slope is −0.52
- S3 (`diag_floor.py`): survey points held out of the survey lie a median 10.2 mm from their nearest neighbour, so the measure cannot reach 5 mm. The returns lie 0.57 mm from the local plane. The vertex error was moved to the local plane before the full run
- A1 (`diag_a1.py`): Chapter 16 placed returns in squares from 64-bit coordinates, this chapter from 32-bit ones. Exactly 2 returns enter the region and none leave it, the farther one 0.64 µm from an edge. R1 matches every triangle, because Chapter 18 used both returns in the margin

## Expectations

- Slope under static geometry between −0.5 and −0.3. Measured −0.373
- Range bias flattens the curve. Measured −0.036
- Pose error flattens the curve. **Wrong**, −0.381, because the simulated pose error was new in every sweep

## Problems found on the way

- The first static curve was flat at 15.9 mm. The simulation had moved each return to the depth of its nearest survey point, which leaves it off the surface on slanted rays (`diag_static.py`)
- R1 first failed by up to 8 of 486,825 triangles, from the 32-bit rounding above
- The first full run stopped on an invalid multiply in the walker code, the second at the memory limit with two of the largest fusions at once
- The fixed footprint was added before the full run, after a smoke run showed the all-vertex median rising as new surfaces entered

## Runs

The first full run took 4 hours 53 minutes, the published one 7 hours 54 minutes with the same results. A run from a clean clone gave the same results. `diag_static` and `diag_floor` first failed there, because they looked for Chapter 18's records only in the run directory. They were corrected and then gave the same numbers.
