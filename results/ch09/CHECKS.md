# Chapter 9: run records

| Check | Demand | Outcome |
|---|---|---|
| P0 | score below half the mean of the distance map over the image, every camera | fails: 6.26 of 10.44, 8.06 of 10.26, 6.29 of 9.90 px. Cause tested (`diag_p0.py`): the mean over the image counts sky and lawn. Against the local baseline (mean within 25 px of the returns) the score is lower on 246 of 312 images |
| P1 | a turn of 1° raises the score by more than three standard errors, every axis and camera | passes |
| P2 | every rotation scan lowest within 0.25° of the published value | fails on cam1, roll +0.30°. Tested and rejected: rotation of the rig, translation (`diag_p2.py`), intrinsics, the rotation cam1 to cam0 (`diag_rig.py`, 0.02° from an image-only reconstruction; undecided by its own rule, which looks at roll alone), the firing delay of the lasers (`diag_groups.py`, `diag_map.py`). Cause open |
| P3 | every time scan lowest within 10 ms of the time stamp | passes, within 2 ms |

- Records: `project/{smoke,full}/project.json` and one file per diagnostic. Smoke run with 4 images per camera, full run with 120
- Run again from a clean clone of commit `8ba54ac`: all result files and the figure byte-identical (`diag_p2.json` gains its `intrinsics` key), 51 tests passed
- With the turn of the head added to the azimuths, both predictions of `diag_groups.py` held, P2 failed on cam0's pitch (−0.30°), and the walls became less sharp
- 23 Dec, on the pages: rotation of the IMU against each camera from images and gyroscope, 0.27°, 0.33°, 0.39° from the file; with the turn between Kalibr's and COLMAP's intrinsics taken off, all three share about (0, −0.3, −0.2)° in the base frame (Section 9.1). Delays: IMU 1.3 ms early against the trajectory, 1.8 ms late against the images (Section 9.2)
- Statement refuted on 23 Dec: that a time offset imitates the 0.9° between gyroscope and trajectory. With both estimated together the angle stays at 0.86°
- `labs/ch09/diag_delay.py` (23 Dec): planted delays of 0.5, 2 and 7.3 ms come back at 98.1 % on the page's way and at 100.0 % when the gyroscope goes through the same interpolation and differences as the trajectory. The cause is unequal smoothing, not the first-order formula as the page had said. Delay then −1.20 ms (−1.27 before)
- `labs/ch09/diag_base.py` (23 Dec): sweeps taken near each other at headings 60° or more apart, 60 pairs, fit best with the LiDAR turned by −0.25 ± 0.06° about the vertical on the base, −0.00 ± 0.03° about x, +0.03 ± 0.03° about y. A planted +0.4° moves the answer by −0.39° (known answer, passes). Rule: the mounting cannot hold the 0.86°. Two first runs with 20 pairs gave +0.09 ± 0.08 and −0.30 ± 0.12, so the standard errors are probably too small
- `labs/ch09/diag_shift.py` (23 Dec): chi-square of the near and far minima of pitch and yaw 24.4 (9 dof) for a turn, 42.5 (9) for a shift, 12.0 (6) for both with a shift of 1.4 cm; with the roll 55.7 (15), 74.9 (15), 43.0 (12). Assumed ranges 4 and 10 m
- Returns on sky at the published calibration (Section 9.4): two of 40 images give 5.4 of the 7.2 per 1,000. They are twigs over the rig; returns taken 2 s earlier or later lie within 6 to 12 cm (median) of them, as close as on walls
- Statements corrected on 23 Dec: the 0.86° was said to come necessarily from the trajectory; a translation error was said to be excluded; no comparison was said to spoil a map at 5 m
