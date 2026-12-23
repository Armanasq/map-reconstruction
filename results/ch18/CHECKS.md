# Chapter 18: run records

All values are in the JSON files of this folder.

## Lab, whole walk (`fusion/`)
- T1, sphere of radius 1 m, median radial error at most 5 mm: passes, 2.45 mm (straight line) and 2.75 mm (projective)
- T2, plane at 13 mm with 1 cm of range noise, median error at most 2 mm: **failed** for the straight-line distance, 2.11 mm. Projective 0.68 mm. Cause (`labs/ch18/diag_t2.py`): without noise the straight-line error is 2.7 mm and the projective one 0.4 mm. A plane at -13 mm comes out 2.1 mm too high and one at 0 is 0.3 mm off
- T3, tiles of 2 m give the voxel values of one piece to 1e-9 m: failed at first, because range noise had moved 1,182 of 640,000 end points outside the plane's 4 m square and into nine more tiles, which only the tiled run meshed. The comparison was then restricted to the square's own four tiles, tolerance unchanged, and passes
- A1, every return updates at least one voxel: passes, 202,706,152 of 202,706,152 for both distances
- R1, the scores of the voxel means equal Chapter 16's to 1e-12: passes
- Smallest detectable differences, computed before the run: 0.03 in precision and 0.008 in recall against the voxel means, 0.024 in precision between the two distances
- 33 minutes on 24 threads, 65 minutes summed over processes, peak memory 17.4 GB. An earlier run beside another job took 50 minutes
- A run in a clean copy of commit 9da87b7 gave every score and check in every digit. T2 failed there as before

## Weights, band and least counts on four squares (`weights/`)
Subset: the four 25 m squares with the most returns, chosen without the survey. Predictions and checks were written before the first run (docstring of `labs/ch18/weights.py`). Run once.
- R1, the mesh with equal weights has the triangles of the lab's run, square by square: passes
- N1, precision samples and recalled points only fall as the least count grows: passes
- A1, the squares hold the 73,859,403 returns that Chapter 18 counted: **failed** by 2, 73,859,405. Chapter 20 found the same two returns and their cause (`labs/ch20/diag_a1.py`): the square is chosen from 32-bit coordinates here and from 64-bit ones in Chapter 16. The check was not changed
- P1, cos^2 against equal weights changes precision by less than 0.01 and recall by less than 0.005: failed in recall, -0.0062 and +0.0063
- P2, at the recall of the unfiltered mesh the thinned voxel means are more precise: held, 0.808 against 0.629, standard error 0.022
- P3, the short band at grazing slants explains the lost recall: failed. (a) 0.5 % of the lost points were seen only beyond 80 degrees, at least half was needed. (b) The band along the normal recovers -67 % of the loss of the mesh with cos weights, at least half was needed
- P4, fading lowers precision or recall by less than 0.005: held, it raises both by 0.024
- Precision of fading minus voxel means at a recall of 0.82: +0.051, standard error 0.006 if the recall follows the mesh with equal weights in every bootstrap draw (`at_equal_recall`, the table of the lab page), 0.016 if it is fixed (`at_fixed_recall`). At 0.85 and above the difference is within two standard errors

## How far the block bootstrap can be trusted (`error_bar/`)
Used in Section 13.4. Predictions written before the first run (docstring of `labs/ch18/error_bar.py`). Run once.
- Replicates: 20 disjoint sets of sweeps on the four squares, fused mesh against voxel means. A1, the sets hold every return of the squares once: passes. Difference in precision 0.0460, spread over the sets 0.0010, mean bootstrap error with 10 m blocks 0.0108. In recall 0.0100, 0.0006 and 0.0058. Prediction that the bootstrap error is the larger one: held
- Block sizes: Chapter 16's four methods against the voxel means, whole walk, blocks of 5, 10, 20 and 40 m (776, 236, 77 and 24 blocks). K1, the differences agree with Chapter 16's record to 0.002: passes, 0.0006. Prediction that the error grows with the block for three of four pairs: held for all, by 1.2 to 2.1 from 10 to 40 m
- The smoke runs warn of a division by zero in bootstrap draws that hold no survey point, with 6 blocks or fewer. The full runs give no such warning
- With 20 times fewer sweeps the mesh gains 0.010 in recall over the voxel means. With all sweeps of the same squares it loses 0.072

## Weights at ten places (`ten_places/`)
Used in Section 18.4, whose measurement it repeats at sweeps 600 to 6000 in steps of 600. Predictions and checks were written before the first run (docstring of `labs/ch18/ten_places.py`). A separate check had already run equal weights and cos^2 there, so those two were not blind. Run once.
- K1, the medians of the four weights at sweep 3000 are those the page prints, to 0.1 mm: passes
- K2, the error of the ground returns measured as a height, without plane or normal, agrees to 3 mm: passes, 0.7 mm at most
- K3, a survey raised by 20 mm lowers the error of the ground returns by 20 mm +- 1 mm: passes, 19.5 to 19.9 mm
- P1, cos and the formula give a larger median error than equal weights at eight places or more: held at all ten, by 0.8 to 2.7 and 0.9 to 3.1 mm. cos^2 by 1.5 to 3.9 mm
- P2, the ground lies below the survey at all ten places with every weight: held, 7.3 to 18.2 mm with equal weights, 8.8 to 22.1 mm with the others
- Walls: -2.4 to +28.7 mm with equal weights at nine places, no wall at the tenth
- Ground returns by slant: below 60 degrees 10 to 28 mm low, 75 to 80 degrees -0.7 to +8.8 mm, beyond 80 degrees 2.6 to 12.5 mm high

## Corrected statements
- Sections 18.2 to 18.4 called the plain mean the best answer for beams of all slants. It is for one slant only. With several, a return counts 1/cos(slant) per update and cuts more voxels
- Section 18.2 blamed the projective distance for an error of 1.85 mm at 70 degrees. It comes from the end of the band and is 0.01 mm with a band of 30 cm
- The hands-on page once compared a mesh whose block grid left strips of the square empty, with a recall of 0.899 instead of 0.946
- Section 18.4 called the offset of one 10 m square a bias. One square could not show it, the ten places do
- Section 18.5 gave six updates per return without carving. It is about ten
- Section 18.6 said that an object thinner than a voxel does not appear in the mesh because no voxel behind it turns negative. That depends on the columns beside it. A strip 2 cm wide, seen from the front, is drawn 5 cm wide and within 2 mm of its plane where it reaches into two columns of voxels, and is missing where it lies inside one (`tests/test_tsdf.py`)
