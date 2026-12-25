# Chapter 29: run records

`labs/ch29/lio.py` on Keble College 04, variants `lio` and `lio_cv`. The smoke run has 600 sweeps, the full run the whole walk (68 and 70 minutes, no warnings). Criteria were written before the first scored run.

| Check | Demanded | Smoke | Full | |
|---|---|---|---|---|
| L1 | gyroscope against the reference per sweep, median at most 0.1° | 0.038° | 0.044° (90th percentile 0.19°) | pass |
| L2 | own preintegration against gtsam's, at most 1e-6 relative | 5e-9 | 3e-10 | pass |
| L3 | constructed sequence turning at up to 86°/s: end within 5 cm and 0.5° | first run 6.3 cm, **failed**; then 4.83 cm, 0.104° | 3.84 cm, 0.040° | pass after the repair |
| L4 | one pose per sweep with at least 1,000 returns | 600 of 600 | 6,827 of 6,827, counted separately | pass |

- L3 failed because the estimator started at 0 m/s while the constructed path moves at 1.2 m/s. With the true start velocity the error is 1.97 cm (`diag_l3.py`). The estimator now registers the second sweep to the first for its start velocity (prior 0.3 m/s). The limit was not changed. Constant-velocity de-skewing ends 14.5 cm and 0.19° off on the same sequence
- iSAM2 stopped at its first update with "indeterminate linear system". The Jacobian had full rank, 30 of 30, with singular values from 3.5 to 5.4e5. Levenberg-Marquardt and iSAM2 with QR solved the system. Why Cholesky failed was not traced
- Drift of `lio` minus `lio_cv`: −0.049 percentage points per 100 m, standard error 0.029 (paired block bootstrap, 69 segments), not resolved
- The order of the variants was as predicted, and the ATE of `lio` was below the predicted 1 m
- `diag_prior.py`, first 120 s: we predicted a stated uncertainty below 4 cm for the absolute factor (1.1 cm), at least five times more for the relative one (2.57 m), and hardly any change of the trajectory (**failed**, ATE 0.073 m against 2.79 m). It reproduces the lab's trajectory to 5e-10 m. Section 29.5 had called the relative factor honest until 23 December, because it compared the ATE with the stated error of the last pose. The error of that pose, 17.6 m, is 7 times the stated one
- The L4 count also confirms check O3 of Chapter 28 on its full runs
- `recon3d/inertial.py` is tested by `tests/test_inertial.py`. Its first version levelled the world once and failed the made-up hall ("up" wrong by 1.9°, limit 0.5°). With gravity in the state the test passes on four made-up walks
- With `sigma` between 1 and 30 cm the ATE at the hard place stays between 0.6 and 1.7 cm. We had expected it to matter
- An earlier `InertialOdometry` with gravity fixed at the start was sensitive to `sigma`: over forty seconds around the hard place its ATE was 3 cm with 3 cm, and with 30 cm it ended 2.3 m away
- Hands-on page, Step 6: joined at one of the nine poses after the first, the last pose is 13 to 58 mm off instead of 44 mm
- Both full runs were repeated from a clean clone (commit `971cc11`): both trajectories are equal byte for byte, every score is equal

## Engineering page

What we predicted, and what came out:

| Question | Predicted | Measured | |
|---|---|---|---|
| miss of the third reference pose, median | 1.1 to 4.4 mm | 1.18 mm | held |
| part of it that the bias explains | at least half | 0.24 mm left | held |
| growth of the first-order error with the bias change | slope 2 ± 0.2 | 2.00 | held |
| first-order error over one sweep, Chapter 8's bias | below 1e-6 rad | 1.7e-10 rad | held |
| ours against gtsam's correction | within 1e-8 | only over 0.1 s | **failed** at 1 and 5 s |
| best shift of the midpoint rule | about −1.25 ms | −1.0 ms, grid 0.5 ms | held |
| clock 5 ms off | ATE below 1 cm, thickness below 2 mm | −0.04 cm, 1.6 mm | held |
| clock 20 ms off | more than 3 mm of thickness | 8.6 and 10.0 mm | held |
| extrinsic 1° about x | ATE below 1 cm, thickness below 1 mm | 0.89 cm, 4.9 mm | **failed** |
| L1 with the extrinsic 1° off about x | rises by less than 0.01° | 0.042° to 0.065° | **failed** |
| forecast after 1, 2, 5, 10 s without LiDAR | 1 to 5 cm, 3 to 15 cm, 0.2 to 0.6 m, 1 to 3 m | 3.1 cm, 6.5 cm, 11.1 cm, 0.90 m | the last two better than predicted |
| pose within 5 cm one second after the gap | yes up to 2 s, no after 10 s | 1.3 cm after 2 s, 6.6 cm after 10 s | held |

Rule for the cause of the thicker walls, fixed before the run: a sensor is the cause if it alone gives at least 80 % of the increase, undecided if neither reaches 50 %. Accelerometer 120 %, gyroscope 6 %.

Correction of 23 December to the first row: the reference poses used are not 0.1 s apart. Over the 400 starts the two intervals are 80 and 76 ms in the median, so the bias should cause 1.26 mm in the median and not 2.18 mm. The limit of the three-pose test, twice that miss, was 4.4 mm and is now 2.51 mm. None of the six verdicts of that test changes (correct code 1.18, gravity sign 112, gravity in the start frame 1.40, rotation first 1.18, clock 5 ms late 1.26 mm; the inverted extrinsic does not enter it).

The five Jacobians written one by one on an earlier version of the page agreed with central differences to 2.4e-7 relative. The page now uses the one matrix of Section 29.1, tested there and in the page's own test.

Why the walls get thicker (150 sweeps, thickness with one part of the map from the spoiled run and the rest from the calibrated one; rule written before the run: a part that brings back 80 % of the increase is the cause, undecided if none reaches 50 %; prediction: the clock acts on the orientations, the accelerometer on the positions).

| mm thicker | whole run | points (de-skewing) | orientations | positions |
|---|---:|---:|---:|---:|
| IMU clock +20 ms | 9.0 | 2.7 | 11.2 | -0.2 |
| accelerometer turned 1 deg about x | 6.1 | -0.1 | 2.4 | 4.8 |

- Clock: the orientations are the cause (124 %). Accelerometer: positions 79 %, just under the 80 % of the rule, so the main part but not the only one.
- Refuted: "de-skewing is the likely reason", which the page said before. It accounts for 30 % with the clock and nothing with the accelerometer. For the extrinsic itself (+4.9 mm) the poses give 101 %, the points -2 %.
- The fused orientation is within 0.02 deg of the gyroscope's forecast and 0.3 to 0.6 deg from the registered one: the estimator follows the gyroscope. With the clock 20 ms late the turn from sweep to sweep is off by 0.46 deg against the reference, as calibrated by 0.10 deg.
- After 15 s the accelerometer bias in y differs by 0.06 of the 0.17 m/s^2 that would cancel the tilt.
- Not explained: with the clock the orientations alone give more than the whole run.

Not tested: which step makes gtsam's rotation differ from repeated integration by about 1e-6 rad after 1 s; why the bias states do not absorb a constant tilt within 15 s; L3 with the sign of gravity flipped; a gap whose forecast is off by more than the 1 m search radius; whether calibration or misaligned gyroscope axes explain the fitted extrinsic.

`InertialOdometry` with its defaults over the whole walk: `labs/ch40/plain.py`, `results/ch40/plain.json` (checks A1 to A3 in `results/ch40/CHECKS.md`). ATE 0.0823 m, largest error 0.188 m, 6,827 of 6,828 sweeps; the first begins before the IMU recording. It is the class of the hands-on page with the same settings, which on sweeps 2,550 to 2,749 has 1.0 cm in both programs.
