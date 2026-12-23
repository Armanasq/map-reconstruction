# Chapter 19: run records

Programs: `labs/ch19/vdb.py` (comparison), `errmesh.py` (catalogue of failures), `cells.py` (distances by height and depth in the eight cells, and their pictures), `grow.py` (growing map), `draw.py` (film), `diag_beams.py` (beams per voxel at a slant, cost of the minimum weight in square metres).

## Checks, fixed before the first scored run

| Check | Demand | Result |
|---|---|---|
| V1 | sphere of 1 m radius: median radial error at most 5 mm, with minimum weight 0 and 10 | pass, smoke and full |
| V2 | noise-free plane: median within 1 mm of Chapter 18's 2.715 mm | pass, smoke and full |
| A1 | returns integrated = returns of the input (202,706,152 with duplicates removed) | pass, smoke and full |
| A2 | every triangle in exactly one 25 m square | pass, smoke and full |
| R1 | the control equals Chapter 16's record to 1e-12 | pass, smoke and full |
| E1 | scores recomputed from the redrawn samples equal the lab's to 1e-12 | pass |
| E2 | 50 nearest-neighbour distances by brute force equal the k-d tree's to 1e-9 m | pass |
| E3 | the rebuilt control's scores equal the lab's to 1e-12 (added with the control) | failed at first in the seventh decimal, pass after the samples were rounded to 32 bits like the lab's |
| P1 | `cells.py`: the survey points near the path in each of the eight cells equal the catalogue's exactly | pass, smoke (cell 2) and full |
| P2 | new samples from another seed have a precision and a recall within 0.01 of the catalogue's in each cell | pass, largest difference 0.0012 |
| P3 | the share of the mesh's area within 5 cm is within 0.01 of 0.8376 | pass, 0.8359 |
| P4 | 50 vertex distances by brute force equal the stored ones to 1e-6 m | pass, smoke and full |
| G1 | the last frame of the growing map has 5,070,608 triangles | pass |
| G2 | 40 frames | pass |

## Changes and failures

- Smoke run: with minimum weight 0 and hole filling the sphere had a median error of 4.1 mm, a mean of −48.7 mm and a 99th percentile of 164 mm. Without hole filling the percentile was 7.6 mm, the median 2.47 mm and the mean 2.38 mm, against 2.45 and 2.36 in Chapter 18. The extra mesh was changed to no hole filling before the full run. The stated settings and the checks were not changed
- Failed prediction: about 1.10 million triangles for the extra mesh of the 60 smoke sweeps, as in Chapter 18. It had 816,832. Chapter 18's fusion gives 1,099,588 under its own edge rule and 819,861 if all eight voxels of a cube must be updated (`diag_mesh.py`). The cause of the last 3,029 was not tested on these sweeps
- The grids of the two programs are the same. The library takes the floor of the position in voxels, so cell i runs from i·v to (i+1)·v and the distance is evaluated at its centre, as in Chapter 18. Four vertical rays at x = y = 0.07 m on a 0.1 m grid confirm it, with the first vertex of the mesh at 0.05 m and not at 0.10 m
- The first full run stopped on a corrupt read. Forked workers shared the parent's file handle. Of 80 sweeps, 71 reads failed that way (69 and 59 in two repeats) and none when each worker opens the archive (`diag_race.py`). Both runs were repeated after the fix
- The ranking of the recall failures (Section 19.5) was changed once after the first full run, from all missed survey points to those that the control has. The same four cells are picked in another order. The first ranking is kept as `recall_fail_raw`

## Correction, 23 December: beams at a slant and missed area

Section 19.1 counted the beams through one face of a voxel, v² cos θ, and concluded that a slanted view lengthens the wait for a weight of 10. A voxel is updated by every beam that passes through it, so the count follows its shadow, v² (|ux| + |uy| + |uz|), and a slant shortens the wait. Section 19.3 gave each 5 cm cell with a survey point 25 cm² of wall, which overstated the missed area. Both were found by an outside check and tested in `diag_beams.py` (`diag/diag_beams_smoke.json`, `diag/diag_beams.json`).

| Check, fixed before the first run | Smoke run, 10 sweeps | Full run, 100 sweeps |
|---|---|---|
| S1: at 0°, 45° and 60° the median count is within 5 % of the shadow's | pass | pass |
| S2: the library meshes a wall at 60° with a minimum weight of 80 (50 beams by the face, 137 by the shadow) and not with 180 | pass | pass |
| S3: a plane of known area, points on a 1 cm lattice, measured by the disc rule within 5 % | fail, 14 % too large | fail, 14 % too large |
| S4: the surface that map and survey share has the same area by both measures within 10 % | fail, 104 against 68 m² | pass, 184 against 183 m² |

Causes, each with a test. S3: 12 of the 81 lattice points in a 5 cm disc lie exactly on its rim, and π·25/69 = 1.138. With points at random places inside their squares the area is right to 1 % (S3b). S4: the 5 cm tolerance also counts survey beyond every edge of a mesh, and the mesh of ten sweeps is full of holes. With a tolerance of 1.5 cm along the surface the areas are 74 and 68 m² (S4b). S3 and S4 stay failed.

The price of one square metre less of false surface was 0.6, 1.4, 4.9 and 53 m² of wall for the steps 1 to 2, 2 to 5, 5 to 10 and 10 to 20. It is 0.5, 1.1, 3.9 and about 40.

The class tables of Chapters 17 and 19 count the 4 cm survey and the totals the 1 cm survey. From the same samples the control finds 0.8648 of 13,013,207 points and 0.9045 of 56,805,957 (`diag/diag_beams_surveys.json`).

## Correction, 23 December: what fails in the eight cells

Section 19.5 had been written from the pictures. It said that the crown of the tree in cell 2 is more than 25 cm from any survey point, that the false surface of cells 1, 3 and 4 is foliage, and that cell 5 loses a gable and a bay window. `cells.py` measured it (`cells/full/cells.json`):

| Cell | east, north of the start (m) | What fails |
|---|---|---|
| 1 | 38.5, −9.8 | 58 % of the false samples more than 30 cm in front of the wall, median distance 7.8 cm |
| 2 | 73.5, 20.2 | crown 6.0 to 8.5 cm from the survey in the median, by height; ground under it 96 cm, 90 % of it beyond 25 cm |
| 3 | 18.5, −9.8 | median distance of the false samples 8.5 cm |
| 4 | 43.5, 25.2 | 74 % of the false samples more than 1 m behind the wall, median distance 94 cm (distances are cut at 1 m) |
| 5 | 13.5, −29.8 | lost points 2.2 to 6.5 m behind the face of the building (5th and 95th percentile), 95 % below 3.9 m |
| 6 | −61.5, −29.8 | 62 % of the lost points above 10 m |
| 7 | 8.5, −54.8 | 85 % below 6 m, 72 % within 30 cm of the wall's face |
| 8 | 8.5, 0.2 | 42 % below 3 m, 32 % above 10 m |

The object in front of the north range in Section 19.3 is a parked van. The text had called it a shrub. No vertex of the 5 cm mesh lies outside the survey's box, so the pictures have no grey part.

## Smallest detectable differences

From Chapter 18's records: about 0.024 in precision and 0.014 in recall against the control, about 0.0004 and 0.0003 between two fusions of the same returns.

## Second run

A run from a clean clone gave the same scores in every digit and the same 5 cm mesh, byte for byte.
