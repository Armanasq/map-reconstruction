# Chapter 27: checks and run records

| Check | Smoke | Full |
|:---|:---|:---|
| K1, a sweep and its copy moved by 0.3 m and 3 deg, 1 cm noise: local methods within 1 cm and 0.1 deg, global within 10 cm and 1 deg | pass | pass: local within 0.61 mm and 0.0049 deg, global 22 mm and 0.048 deg |
| K2, point-to-plane from the reference start, one sweep apart: median within 3 cm and 0.3 deg | **fail**: 2.0 cm and 0.508 deg over 4 pairs | pass: 1.9 cm and 0.285 deg over 60 pairs |
| K3, all trials present and finite | pass | pass: 115,200 |

The failed K2 of the smoke run has not been waived. With the 20 nearest neighbours for the normals the 60 pairs give 1.0 cm and 0.117 deg (`diag_basin.json`).

## Predictions

- Larger translation basins for point-to-plane and generalised ICP than for point-to-point at every separation: held at one and two sweeps, failed at five, ten and twenty.
- With the 20 nearest neighbours the first prediction holds for point-to-plane at every separation (it returns from 2 m in at least 99.6 % and from 20 deg in at least 99.4 % of the trials, point-to-point in 75 to 94 % and 54 to 78 %; `diag_basin.json` for 1, 5, 20 sweeps, `diag_basin_2_10.json` for 2 and 10, both with the known answer passed). Generalised ICP was not run again.
- Basins shrink with separation: failed. Those of the ICP variants grow, NDT's do not change.
- The unrefined global result lies further from the reference than point-to-plane's: held for translation, failed for rotation at one, two and five sweeps. The normals within 1 m caused the failure: with the 20 nearest neighbours point-to-plane lies 0.117, 0.128, 0.156, 0.141 and 0.185 deg from the reference at 1, 2, 5, 10 and 20 sweeps, the unrefined global result 0.22, 0.25, 0.28, 0.30 and 0.37 deg (`diag_basin.json`, `diag_basin_2_10.json`).
- More failures where the least eigenvalue is small: held weakly, rank correlations -0.14 to -0.21 for the ICP variants, -0.01 for NDT. Not decided: failures of point-to-plane 25.9 % in the weakest quarter and 21.1 % in the rest, 95 % interval of the difference -1.7 to +11.4 points with the 60 places resampled (`diag_weakest.json`, `starts`). The page had given 12.4 and 8.8 % for a set of trials that is not recorded.
- The acceptance rule (270 new pairs): at most one wrong pose accepted in 90 and at most five right ones refused, held. Exchanging only the eigenvalue in the first rule changes nothing, held (0 of 270). First rule: 14 wrong accepted, 15 right refused. New rule: 0 and 9. Offered were 124 wrong poses, so 0 of 124 leaves an upper 95 % limit of 2.4 % if they were independent. They share places and one college.
- Engineering page: N1 and N2 (normals) held. L1 (ground alone cannot register a copy) failed for both normal rules. L2 (below 1 cm for shares of wall from 1 %) and L3 (spread within a factor 3 of the prediction) held with the 20 nearest neighbours and failed with the limited rule. Sweeps without de-skewing: both predictions failed (that the shift follows the speed and the turn the turning rate). The cause was found on 23 December, see below. Stopping on the residual changes the median result by less than 1 mm, held.
- The tests of the ground, the basins and the gyroscope (`diag_basin.py`, `diag_whose.py`) had no written prediction.

## Two tests of 23 December 2026

Criteria written before each run, in the docstrings.

- `diag_shift.py`, 120 pairs of Keble College 04 at places not looked at before and 120 of Keble College 03: the shift caused by missing de-skewing follows from the change of motion between the two sweeps, with no fitted number. S1 (hand calculation, 4.77 cm), S2 (round trip) and the hypothesis on both walks pass. Share of the variance explained, sideways and vertical shift: 0.94 and 0.93 (04), 0.87 and 0.90 (03); forward shift 0.67 and 0.75; turns 0.77, 0.77, 0.30 (04) and 0.59, 0.72, 0.57 (03). The same mean motion in both sweeps moves the pose by 1.5 and 1.2 mm. Where the motion is made constant within each sweep the prediction explains 0.90 to 0.99 of all six, so the rest is motion that changes within a sweep. The control (pairs exchanged) **failed** in the first smoke run because the one random exchange left the pair with the largest shift in place; it is now the mean over exchanges that move every pair, same limit, and passes.
- `diag_weakest.py`, 120 places: W1 (formula on a synthetic scene), W2 (spread larger along the weakest than along the strongest direction in at least 75 % of the places: 92 %) and W3 (rank correlation of predicted and measured spread: 0.66, 95 % interval 0.55 to 0.75) pass. The smoke run of 6 places could not decide W3.

## Statements corrected after the review of 23 December 2026

- The degeneracy measure was the smallest eigenvalue of the translation block, which cannot show a free turn. In the review's round rooms it passes while the turn is 8 to 10 deg wrong. (The room of Section 27.3 is another one, 6.8 deg wrong.) `Fit` now carries the smallest eigenvalue of the whole scaled matrix. The old number stays in `weakest` and `direction`.
- The first acceptance rule let 3 wrong registrations through and refused 3 right ones, of the 90 it was first judged on. The new one was chosen on these 90.
- The 13 cm of the ground-only registration had been explained by its weak geometry, which accounts for 1.4 cm.
- The spread of the shift was taken from the inverse of the translation block. It now comes from the full inverse, a factor of 1.0 to 1.3 on the page's scenes and up to 3 along a corridor with slowly bulging walls.
- The growth of the basins had been explained by the sampling of the rings.
- The disagreement between registration and reference had been given mostly to the reference. One sweep apart with Open3D's normals it is nearly all the registration's, and one second apart with the better normals it is half and half.
- RANSAC refitted its result once. It now refits until its set of pairs is stable and raises an error if no draw was valid. The 14.1 cm once printed was one draw of a method whose spread over ten seeds is 3 to 11 cm.
- "The registration is as good as the reference" and "an error that changes from sweep to sweep would not hide": withdrawn. The gyroscope was fitted to the reference, and the reference may have used it. In three of the four cases de-skewed with the gyroscope its variance comes out negative (-0.062, -0.019, -0.037 deg as signed roots).
- The loop factors of the hands-on page were given as the size of the covariance's error. They are lower limits.
- `kabsch` refuses points on one line, unless the caller states that only the distances are used.
- A residual for a wrong pose is now always given with its matching limit.

## Runs

- The first full run (`full_v1`) used Open3D's RANSAC, which does not repeat. The global method was rewritten with a seeded generator and all runs were repeated. The local results were identical, except that the errors of point-to-plane and generalised ICP in K1 differed in the twelfth digit (threaded reductions in Open3D).
- The full run was repeated from a clean clone on 24 December (`clean/full/`). All 115,200 trials and 300 global registrations give the same poses and verdicts, only the times differ: a global registration took a median of 12.3 s one sweep apart, with other programs running, against 9.5 s. K1 differs in the twelfth digit.
- The lab (Section 27.6) was not run again after Sections 27.1 to 27.3 were rewritten.
- Exercises 4, 5 and 7 were worked through on 23 December with the code printed in their solutions. No prediction was written for 4 and 7.
  - Exercise 4 (NDT with 2 m cells, then 1 m; 60 consecutive pairs, two starts of each size). Known answer, written before the run: 1 m cells alone return as in the full run (3 to 5 % from 2 m, 22 to 26 % from 20 deg), within three binomial standard errors. Pass: 3 and 30 of 120. The run used a vectorised copy of `NDT.score`, equal to the original in score, gradient and matrix to 1e-10. Returns from 2 m, 4 m, 20 deg, 45 deg of 120: 2 m cells 117, 18, 101, 9; both passes 117, 34, 109, 21. Median distance from the reference 0.70 cm and 0.090 deg (1 m), 1.06 cm and 0.082 deg (2 m), 0.75 cm and 0.090 deg (both).
  - Exercise 5 (basin radii at 10 cm and 1 deg from `full/trials.npz`). Known answer: at 5 cm and 0.5 deg the radii of `full/register.json` come back, pass.
  - Exercise 7 (the four limits on 90 ground-only pairs and 90 synthetic round rooms). Ground: 38 right, 50 wrong, 2 without a result; the least eigenvalue above 0.01 lets 1 wrong through and refuses 35 right. Rooms: 7 right, 83 wrong; it lets 0 through and refuses 7. The four limits together accept no wrong pose and refuse 36 and 7 right ones.
- `diag_whose.json`, `loop_over_predicted_sd` of `k20, 10 apart` is the table of the hands-on page. Its factors are the larger of each column rounded up, 5, 4, 12, 5, 5, 4 (4, 4, 12, 5, 5, 5 before 23 December).
- The normals of the engineering page: 870 of the 13,504 points of its target have fewer than three points within 1 m, and Open3D gives all of them the normal (0, 0, 1). They had been counted as horizontal ground.
- TEASER++ and fast global registration were not run, because neither Python package is installed.

## Numbers behind Section 27.7 and the lab

- Bias test (`diag_k2.json`, 40 pairs): the error points backwards along the true motion in 47.5 %, so there is no pull towards zero motion.
- Triangle, one sweep apart (`diag_k2b.json`, 40 triples): median 0.215 deg, between 0.19 and 0.30 deg when iterations, matching distance, voxel size or de-skewed clouds change one at a time.
- Gyroscope (`diag_whose.json`, 80 registrations of 40 places), errors per axis, one sweep apart: registration 0.19 to 0.21 deg, reference 0.02 to 0.07 deg; with the 20 nearest neighbours the registration has 0.06 deg. One second apart with the better normals both have about 0.07 deg, and the plain triangle shows a quarter of the registration's share. Bias, scale, mounting and clock of the gyroscope: 13 numbers fitted to the reference at 1,792 moments; mounting 0.87 deg from the calibration.
- One sweep de-skewed with the reference and with the gyroscope differs by a median 0.5 cm and 0.045 deg as a rigid body.
- Near misses (`diag_basin.json`): starts from 0.25 and 0.5 m failed in 5.8 and 9.6 % at one sweep, ending a median 4.9 cm and 1.08 deg off. None of 613 failed trials from starts of at most 1 m or 10 deg came back with 1,000 iterations and tolerances of 1e-12. In 86 of 104 paths examined the cost rose by more than 1 % above the higher end (median 6 % one apart, 2 % twenty apart). With the better normals no such trial failed.
- Open3D's RANSAC on one input: 18.8 mm in the smoke run, 7.6 mm in the full run.
