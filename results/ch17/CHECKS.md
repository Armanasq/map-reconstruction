# Chapter 17: run records

Program: `labs/ch17/carve.py` (carving), `diag_baseline.py` (filters without rays), `diag_incidence.py` (angle of incidence).

## Checks, fixed before the first scored run

| Check | Demand | Smoke (60 sweeps) | Full walk |
|---|---|---|---|
| K1 | three rays worked by hand, and 2,000 random rays against exact geometry | pass | pass |
| K2 | the clamp by hand: −2.000, 3.511, 2.295 | pass | pass |
| K3 | synthetic room: at least 95 % of the cluster removed, at least 99 % of the wall kept | pass | pass, 300 of 300 cluster points removed, every wall point kept |
| A1 | rays cast = returns read = returns in the control (202,706,152 on the full run) | pass | pass |
| A2 | every control point's 10 cm cell is tracked | failed at first, pass after the fix below | pass |
| R1 | the control scores 0.81423 / 0.14499 (smoke) and 0.55308 / 0.90450 (full) to 1e-5 | pass | **failed**, stays failed |
| R1b | the control equals the unrounded values of Chapter 16's record to 1e-12 (added after R1 failed) | pass | values equal in every digit |

R1: the recall is 0.9045213339157371, which is 2.1e-5 from the typed reference 0.90450. The reference had been copied from a table rounded to four digits and padded with a zero.

## Corrections during development

- K1 and K2 first failed in the unit tests because of errors in the values worked by hand. The diagonal ray crosses y = 0.1 at 22.7 % of its length, before x = 0.1 at 25 %. The upper clamp of the library is 3.511, not the paper's 3.5
- K1 then failed on 15 of the 2,000 random rays, each with one cell more than the reference, which sampled the segment every 0.05 mm. The segment runs 6 to 47 µm inside those cells. An exact intersection replaced the sampled reference. The criterion was kept
- A2 first failed on 8 of 706,823 control points, all within 1.5 µm of a cell face. The control stores 32-bit positions and the lab keyed 64-bit ones. The end points are now rounded to 32 bits

## Expectations written before the runs

- Gain in precision by carving at most 0.020. Measured 0.102. The limit had been computed for Chapter 15's 1 cm map (precision 0.807), and the carved map is Chapter 16's 5 cm voxel map (0.553)
- Smallest detectable change on this walk: 0.0034 in precision, 0.010 in recall, about 0.024 in the recall of thin structure
- Gain of the return-count filter at least 0.08. Measured 0.198
- Perfect plane on the engineering page: below 45° at most 2 % lost (measured 8.5 %), above 75° at least 25 % (measured 47 %, 170 points)

## Smoke result

Carving removed 18.7 % of the points and changed precision by −0.0125 (se 0.0061) and recall by −0.019 (se 0.005). Of 132,466 removed points, 115,064 lay within 5 cm of the survey.

## Second run

A run from a clean clone gave the same scores in every digit.
