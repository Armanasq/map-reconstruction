# Chapter 4: run records

All values are in the JSON files of this folder. Limits were written before the run they judge.

| Check | Demanded | Came out |
|---|---|---|
| `tests/test_ch04.py` | 16 property tests of `recon3d/se3.py` against SciPy and hand-worked cases | pass |
| I1 (`interp`) | slope of the median interpolation error between 0.1 and 0.2 s spacing within 1.6 to 2.4 | position 1.93, rotation 1.52: **failed** |
| I2 (`interp`) | a constant-rate motion on the file's time stamps reproduced within 1e-9 | pass, 2e-13 |
| J1 (`gaps`) | on a synthetic motion of constant accelerations the error is s(1 - s) a g²/2 within 1e-9 m and rad | pass, 5e-11 m and 9e-14 rad |
| J2 (`gaps`) | exponent between true gaps of 50 and 100 ms, in the middle, within 1.6 to 2.4 | pass, position 2.00, rotation 1.70 |
| J3 (`gaps`) | the gyroscope's median errors within 15 % of the trajectory's at 50, 100 and 200 ms, its exponent within 0.15 | pass, ratios 0.993, 1.000 and 0.998, exponents 1.39 and 1.40 |
| P1 (`cov`) | first-order covariance within 3 % of Monte Carlo at 1° per axis | pass, 0.24 % |
| P2 (`cov`) | shift of the mean equal to its closed form within 4 standard errors at 1°, 10° and 30° | pass, within 1.2 |
| K0 (`extrinsic`) | the correct chain gives Chapter 1's pooled median within 1e-9 m. It shows only that the same code ran twice | pass, 2.1086 cm |
| K1 (`extrinsic`) | returns under V1, V2 and V3 move by the calculated distance within 1e-6 m | pass, within 6e-14 m on 439,962 returns |
| K2 (`extrinsic`) | a yaw error of 180° on the correct chain reproduces V1 within 1e-9 m | pass, 3e-14 m |
| Y0 (`ground`) | the median distances at yaw errors of 0°, 1° and 180° equal those of `extrinsic` within 1e-6 m | pass, equal |

## Cause of the failure

I1 stays failed. The first explanation, written after the first run, was that its median pools the dropped poses, which at 0.2 s spacing lie at a quarter, a half and three quarters of each gap. `gaps` (December 2026) showed that this is not enough:

- `interp` took every k-th pose to be k times 50 ms apart. Of the spacings in the file 41 % are below 45 ms, so every second pose gives gaps of 50 to 100 ms (5th to 95th percentile, median 80), and the hidden pose lies between 0.13 and 0.88 of its gap. The "midpoint" slopes 2.19 and 1.80 of the first record mix such gaps
- With gaps chosen by the clock and the hidden pose in the middle, the exponent between 100 and 200 ms is 1.97 for position and 1.40 for rotation. The rotation fails the limit there too. The walker's turning changes within 200 ms, and the gyroscope alone gives the same exponent

The old record holds 0.77 mm and 0.178° at a nominal 0.1 s, and 0.17 mm and 0.051° extrapolated to 0.05 s. The true values are 1.65 mm and 0.351°, and 0.41 mm and 0.108°. J1 to J3 were written before `gaps` ran but were not blind: a reader's check had already shown errors of 1.6 mm and 0.36° at 100 ms. The gyroscope and the reference are not fully independent, because the same IMU may have helped to make the reference.

I2 first asked for a constant-velocity screw motion. This was changed before the first run, because a straight line between positions does not reproduce a helix. The first record gives 8.5 mm for the screw. That is the largest component in the widest gap of 0.25 s. In a true gap of 0.1 s the median is 1.57 mm, and the closed form gives 1.57 mm.

The runs were repeated from a clean copy of the code (commit `daa9394`) with the same results. `gaps` has not been repeated from a clean copy yet.

## Expectations on the pose library page

Written before the cells ran, without pass limits in the code. The page has been rewritten since. The composition of increments is no longer on it, and the formulas are now compared in gaps chosen by the clock.

- Composing 17,438 increments: orthogonality error below 1e-13 in float64 and near 8e-6 in float32, end position within 1e-11 m in float64 and 1 mm in float32, position not improved by re-orthonormalising. All came out so (2.7e-14, 1.1e-5, 8.9e-13 m, 0.15 mm; 0.21 mm with re-orthonormalising)
- Interpolation: nlerp within 1 % of slerp, matrix lerp visibly worse, no gain from the SE(3) geodesic. The last was wrong. Its position error is 4 % smaller at gaps of 200 and 400 ms and 1 % smaller at 800 ms. The cause was not looked for

## Which returns hide a yaw error (`ground`)

An earlier text said that returns pushed along a wall stay close to it. `ground` splits the 439,962 returns by the survey's normal at their correct place. A group was said to hide the error if its median distance rises by less than 2.5 cm at 1°. Ground (54 % of the returns) rises by 0.02 cm after moving 5.5 cm, walls (35 %) by 2.29 cm after moving 9.1 cm. Both are below the limit, the walls only just. `ground` has not been repeated from a clean copy yet
