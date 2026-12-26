# Chapter 28: checks and run records

| Check | Smoke, 600 sweeps | Full, 6,827 sweeps |
|:---|:---|:---|
| O1, VILENS-SLAM scores the published ATE of 0.16 m within 0.01 m | pass, 0.155 m | pass, 0.155 m |
| O2, a constructed flight of 50 sweeps is followed within 5 cm and 0.5 deg, never more than 20 cm off | pass, 4.4 cm, 0.09 deg | pass, 1.5 cm, 0.08 deg |
| O3, one pose for every sweep with at least 1,000 returns | pass, every variant | pass, 6,827 of 6,827, counted separately |

## Predictions about the variants, all failed

- Drift `none` > `cv` >= `cvi`: `none` drifts less than `cv`.
- `oracle` <= `cvi`: the oracle drifts more.
- ATE of `cvi` below 1 m: 14.6 m.

## Dependence on the start (hands-on Step 5)

One pass, no gyroscope, 200 sweeps: the end error is 5.87 m from sweep 2550 and 0.92 m from sweep 2560 (worst error on the way 2.82 m). With the gyroscope it is 0.10 m and 0.15 m. The 5.87 m is not a typical error.

## Iteration limit (first smoke run, `diag_iters*.json`, `diag_freeze.json`)

Most registrations stopped at 30 iterations. Converged but jittering: refuted, 49.7 % of 163 sweeps moved as little as asked, 90 % needed. Limit too low: refuted, 40 % still at a limit of 100. Partners that keep switching: supported, all 300 sweeps stopped by themselves with the matches held after 10 iterations. The odometry holds them since, and the smoke was run again.

## Causes of the jumps

- Fast turns (`diag_turns.json`): refuted. For `cv` 54 % of the bad windows contain a turn above 45 deg/s, 80 % needed; such turns are in 38 % of all windows, 48 % of these are bad against 25 % of the others. This is about all jumps of the walk. The one at 266.5 s does come from a fast swing (hands-on Step 4).
- Clock offset (`diag_offset.json`): refuted, best shift of `cv` zero.
- Error of the reference (`diag_gyro.json`): refuted. Gyroscope against reference 0.060 deg per sweep before 240 s and 0.064 deg after; `cv` against the gyroscope 0.185 and 0.591 deg.
- De-skewing: refuted, the oracle ends at 16.38 m.
- Registration alone (`diag_jumps/reg.json`): contributes, 0.132 deg in the jump window against 0.087 deg early. Denser maps do not halve it. This was first read as a test of the normals, but the 8 nearest points of a denser map lie in a smaller patch and give a worse normal.
- Guess and map (`diag_jumps/replay.json`, 100 s from 230 s): 9.46 m as built, 0.54 m with the reference guess, 3.37 m with the reference map, 0.39 m with both. The rule asked for less than 0.3 m, below the 0.39 m floor, so it names no cause.
- Basin (`diag_jumps/basin.json`): refuted, 2.4 % of the perfect-history guesses outside it in the jump window, 0.4 % early, 5 % needed.
  Corrected on 23 December: this window ends before the loss at 266.5 s, so the test does not exclude the explanation there. The same guess from two exact reference poses is 17.7 deg off at 266.5 s and 12.5 deg at 267.1 s (19.7 and 13.9 deg when both turns are taken from the gyroscope instead of the reference), the largest of the whole walk, against a basin that ends between 5 and 8 deg. Step 4 of the hands-on page computes it. From 230 to 265 s it is never beyond 8 deg, so it explains neither the first jumps of the whole walk (232 to 243 s) nor the error that switches to 5 deg and back from 251 s. For those the 5 % rule was arbitrary too: one guess outside the basin can be enough in a loop, so "refuted" was too strong.
  Measured on the diagnosis page the same day, on a map from the reference: the registration comes back from all 250 such guesses between 240 and 265 s, and not from those at 266.4 s (5.8 deg off), 266.5 s (17.7 deg) and 267.1 s (12.5 deg). Starts turned by 8 deg come back in 81 % of the cases from 100 to 125 s, in none from 240 to 265 s and in all 13 from 265 to 270 s, so the limit in degrees is not the same everywhere.
- Previous pose or twist (`diag_jumps/feedback.json`): neither alone. The reference twist cuts the sweeps over 2 deg by 71 %, the reference start by 50 %, 90 % needed.
- Geometry (`diag_least.json`): not degenerate. Least eigenvalue with turns counted: median 0.045 before the jump, never below 0.036; 0.059 on the good stretch; limit 0.01.
- Normals of the map (`diag_normals.json`, 125 sweeps per window, rule written first): not the main cause. With 100 points per voxel and the 40 nearest, the patch keeps its size (0.35 m against 0.34 m) and the expected error of its normal falls from 4.7 to 2.0 deg. The rotation error in the jump window falls from 0.143 to 0.118 deg, a ratio of 0.83; at most 0.5 was asked for the main cause, at least 0.75 to exclude it. On flat ground the error of a normal agrees with the formula within 13 %.

The runs shown on the diagnosis page are shorter repeats of these tests.

## The odometry of the hands-on page (`recon3d/odometry.py`)

It gave the same poses as the lab's `none` and `cv`, to 5e-14 m on 100 sweeps, before two later changes. It places the first sweep again once its motion is known (without that a test flight has a constant offset of 0.25 to 0.38 deg), and it registers about 1,500 points of a sweep instead of all. The lab still has the bent first sweep. Since 23 December the `Fit` of `recon3d` also carries the least eigenvalue with turns counted. On 140 sweeps from 255 s on, poses, states and covariances of `Odometry` and `InertialOdometry` are the same to the last bit with and without it. It takes 0.3 ms per registration.

Corrected on 23 December: Section 28.3 had put the last motion 0.1 s before the sweep. Its centre lies 0.15 s back, so the limit is 1.1 Hz and not 1.7 Hz, and repeating the last motion is worse than no de-skewing about all three axes.

## Statements corrected on 23 December

- Section 28.1 said that the sideways error of the chain has the size of the formula. With the measured 0.12 deg per step the formula gives 0.75 m, and 0.23 m is there.
- The factor between chain and map after 300 sweeps is 8, where the model gives 50 for a hundred sweeps. The cause was not tested. An error of one sign does not explain it, since the model reduces that by the same factor.
- Section 28.5 said that `lio_cv` of Chapter 29 de-skews with the last motion. It uses the constant motion that leads to the pose predicted by the IMU.

## Runs

- The oracle de-skews 2 sweeps at the ends of the walk with `cv`, because the reference does not cover them. Its first full run had stopped there.
- Times: `cv` 3.6 h, oracle 2.0 h, KISS-ICP 3.1 h.
- Repeated from a clean clone of commit `971cc11`, all five odometries: on the whole walk the trajectories are the same byte for byte, on the first 60 s the scores to 1e-12.
