# Chapter 30: checks and run records

A failed check stays failed. None has been waived.

## Loops within one walk (`labs/ch30/loops.py`)

lio is the LiDAR-inertial trajectory of Chapter 29, cv the LiDAR-only one of Chapter 28.

| Check | Criterion | cv, 300 s | lio, 300 s | lio, whole walk | cv, whole walk |
|---|---|---|---|---|---|
| C1 | a constructed square walked four times, solved from 4.7 m off: within 1 cm of the truth | 8e-12 m: PASS | 8e-12 m: PASS | 8e-12 m: PASS | 8e-12 m: PASS |
| C2 | accepted loops against the reference: median ≤ 5 cm and 0.5°, ≥ 95 % within 0.5 m and 5° | 14.1 cm, 0.44°: FAIL | 1.67 cm, 0.16°: PASS | 1.68 cm, 0.16°, 166 loops: PASS | 14.5 cm, 0.54°, 66 loops: FAIL |
| C3 | 20 false loops added: the ATE of GNC within 10 % | 0.876 m both: PASS | 0.073 m both: PASS | 0.125 m both: PASS | 29.36 m both: PASS |
| C4 | every sweep gets a pose | PASS | PASS | 6,827: PASS | 6,827: PASS |

C3 failed in the first version on cv, 300 s: GNC switched off 16 of 372 odometry steps, kept 12 of 20 false loops and ended 28.6 m off. Cause found by `diag_c3.py`. The odometry has been declared a known inlier since.

Cause of C2 on cv, found by `diag_c2.py`: the same loops registered with clouds placed by the odometry (14.1 cm), by single sweeps (7.0 cm) and by the reference's relative poses (2.6 cm). The test's verdict is "undecided", because its rule asked single sweeps to come within 5 cm. The support is the run on lio, 300 s: 60 loops, 1.67 cm.

Both runs over the whole walk used all 6,827 sweeps and gave no warnings.

Map scores: distances are capped at 1 m, which does not change precision and recall at 5 and 10 cm. Without the cap the search for the cv map, parts of which lie 58 m from the survey, had not finished after 10 hours.

Predictions made before the runs:

| Prediction | lio | cv |
|---|---|---|
| Loop closure halves the ATE | held, 0.353 to 0.125 m. The median error did not fall, 0.112 m before and after | failed, 29.83 to 29.36 m |
| Precision at 10 cm rises | held, 0.418 to 0.499 | held by 0.001 only, 0.008 to 0.009 |
| With 20 false loops, least squares is worse than GNC | held, 41.5 against 0.125 m | held, 42.5 against 29.4 m |

What the ATE of lio consists of (`error_split.py`, `error_split.json`; known answer: the recorded ATE to 1 mm, held):

| | ATE | median | 90 % | RMS x, y, z |
|---|---|---|---|---|
| odometry | 0.353 m | 0.112 m | 0.651 m | 3.7, 3.4, 34.9 cm |
| loops closed | 0.125 m | 0.112 m | 0.164 m | 5.9, 6.2, 9.1 cm |

Uncertainties of the graph with every sigma divided by 6.80 (`claimed.py`, `claimed.json`; called right within a factor of 1.5): claimed over real error 0.51 to 0.57 over 5 to 20 keyframes, 0.68 over 50, 1.02 over 100, 1.36 over 200 and 1.58 over 400. With the steps alone 2.71 over 400, 2.12 m against 0.78 m.

On cv without false loops least squares has a lower ATE than GNC (26.9 against 29.4 m). The reason was not tested.

## Two sessions (`labs/ch30/sessions.py`)

| Check | Criterion | VILENS, 120 s | lio, 120 s | lio, whole walk |
|---|---|---|---|---|
| S1 | transform against the composition of the two alignments to the references: within 0.3 m and 1° | 0.277 m, 2.47°: FAIL | 1.36 m, 2.27°: FAIL | 0.69 m, 2.27°: FAIL |
| S2 | verified loops against the references: median ≤ 5 cm and 0.5° | 5.04 cm, 2.18°: FAIL | 3.15 cm, 0.30°: PASS | 1.88 cm, 0.17°: PASS |
| S3 | at least 10 verified loops | 9: FAIL | 14: PASS | 94: PASS |

- S1, `diag_s1.py`: with every loop replaced by the reference's relative pose the result lies 4.0 cm and 0.17° from the lab's estimate, and 0.72 m and 2.26° from the required value. The local error of the trajectory of walk 04 reaches 1.34 m
- VILENS, `diag_s2.py`: on the reference trajectories the program finds 16 loops, median error 1.99 cm and 0.18°. VILENS has on average 2.7 poses per second in walk 03 and 1.1 in walk 04
- The joint graph of Section 30.4 exists on that page only. Its comparison at the loops was chosen after the cause of S1 was known and does not replace S1

## Computed on the pages

- Section 30.3, cv, whole walk, error over the keyframes: 30.38 m without loops, 29.81 m with the lab's, 29.80 m with exact loops at the same places, 25.53 m with looser sigmas for the bad steps, 24.88 m with 166 exact loops at the places of lio's loops, of which the robust solver switched off 112. An explanation counted as supported if the error fell below half, 15.19 m. None of these did
- The same section, added after review: one exact loop for every keyframe within 3 m of a place seen 60 s or more before, 313 loops. The robust solver switches off 246 and leaves 24.86 m. Plain least squares keeps all and leaves 14.29 m, below half, so "too few loops" is supported by the rule, by 0.9 m. The loops lie in 6 to 9 stretches of the walk, so they are far fewer independent revisits
- Engineering page: GNC was expected to switch at the error computed from the total cost (0.252 and 0.554 m). It switches between 0.245 and 0.25 m, and between 0.52 and 0.54 m, 1 to 6 % earlier. The reason was not tested
- Hands-on page: the fits of the 131 candidates differ from the lab's recorded run by up to 0.017 and the relative poses by up to 0.64 mm, with the same functions in the same order. The reason was not tested

## Not done

- Sequences 02 and 05

## Repeated from a clean clone

Commit `971cc11`: the loops, the loop errors and the trajectory errors of both odometries, on 300 s and on the whole walk, agree with the first runs to 1e-9 m or better. So do the two-session runs.

One stored score was wrong. The two-session run on the reference trajectories compared its transform (S1) with the alignment of the VILENS trajectories and gave 9.12 m and 101°. Against the reference trajectories themselves the error is 1.3 cm and 0.06°, within the criterion. Its loops were not affected, and no page used the score.
