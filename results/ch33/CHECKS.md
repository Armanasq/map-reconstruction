# Chapter 33: run records

All values are in the JSON files of this folder.

## Lab (small run: 60 s at 2 Hz, 357 images; full run: 1,005 images)
| Check, fixed before the first run | Small run | Full run |
|---|---|---|
| S1, the dataset's COLMAP trajectory scores 0.07 +- 0.01 m [Tao et al. 2025, Table 3] | pass, 0.0703 m over 725 poses | pass, same |
| S2, rotations between simultaneous cameras within 0.5 deg of the calibration | pass, 0.057 and 0.119 deg | pass, 0.072 and 0.133 deg |
| S3, registered images do not exceed the input, largest model holds at least half | pass, 357 of 357 | pass, 983 of 1,005 |

- Neither run printed a warning. The small run has 119 frames instead of 120, because one camera had no image within 10 ms of one frame
- When a model registers no image of a camera together with cam0, `sfm.py` counts this as a failure of S2 instead of stopping. After this change the small run was repeated with 6 threads instead of 8 (`sfm.smoke_rerun.json`): ATE 0.0788 against 0.0798 m, points 54,549 against 54,523, cam0-cam1 baseline 102.4 against 99.9 mm. Whether the threads or COLMAP's scheduling cause the difference was not tested
- The full run's database (1.8 GB) is not published
- Both runs were repeated from a clean clone on 24 Dec with the corrected scoring (`clean/`). COLMAP does not repeat to the last digit, so the first records stay and the new ones stand beside them. S1, S2 and S3 pass in both, and the full run again puts 983 of 1,005 images in its largest model

| Corrected scores | Small, first | Small, repeated | Full, first | Full, repeated |
|---|---|---|---|---|
| ATE | 0.0215 m | 0.0214 m | 0.0368 m | 0.0360 m |
| Points, median distance to the survey | 4.5 cm | 4.5 cm | 3.8 cm | 3.9 cm |
| Points within 5 and 10 cm | 55.3 %, 79.5 % | 55.3 %, 79.6 % | 57.8 %, 74.7 % | 57.6 %, 74.7 % |
| Baselines cam0-cam1, cam0-cam2 | 99.8, 75.7 mm | 103.0, 75.7 mm | 86.5, 71.2 mm | 86.7, 71.5 mm |

## Predictions before the full run
- ATE below 0.5 m: **failed** as recorded, 0.603 m
- Points within a median 5 cm of the survey: **failed** as recorded, 8.8 cm
- One model in the small run: held

## The scoring mistake (`diag_lever.json`, 23 Dec)
`sfm.evaluate` carried the 69 mm from cam0 to the rig's base, in metres, into poses in the model's unit. After alignment the scored point was s x 69 mm from the camera (s = 11.73 in the full run, 4.78 in the small run) instead of 69 mm. It affects every ATE and every distance of points to the survey in `sfm.*.json`, `diag_ate.json`, `diag_spacing.json`, `diag_pairing_full.json` and `diag_half_pixel.json`, and by the changed scale the baselines slightly. These records are unchanged. S1, S2 and S3 are not affected.

| | as recorded | lever arm in metres |
|---|---|---|
| Full run, ATE | 0.603 m | 0.037 m |
| Full run, points' median distance to the survey | 8.8 cm | 3.8 cm |
| Full run, points within 5 and 10 cm | 30.0 %, 55.3 % | 57.8 %, 74.7 % |
| Full run, median of the 60 s windows | 0.25 m | 0.011 m |
| Small run, ATE | 0.080 m | 0.021 m |
| Small run, points' median distance | 9.8 cm | 4.5 cm |
| Every fourth frame of the small run, ATE | 0.069 m | 0.018 m |
| Linear pairing over the whole walk, ATE (from the recorded track) | 0.610 m | 0.061 m |
| Synthetic perfect reconstruction in a unit of 11.73 m, ATE | 0.599 m | 3e-14 m |

The corrected ATEs had been seen in an exploratory look before the test, so P1 is not a blind prediction. The other predictions are. Held: the old scoring reproduces the records (K1), the synthetic case (K2), ATE below 0.05 and 0.03 m (P1), points below 6 and 8 cm (P2), baselines change by less than 1 % (P3), windows below 0.05 m (P4). **Failed**: linear pairing below 0.05 m (P5), 0.061 m. The path bends slowly: each minute aligned on its own is off by 0.6 to 2.9 cm, the whole by up to 14 cm in the first 10 s and 13 cm at about 510 s. The correction of a recorded track is not the cause, since on the two stored models it is right to 2 mm. An independent program with its own fit gave the same values (0.0369 and 0.0215 m, 0.061 m), and a lever arm left free in the fit came out at 0.070 m against the calibrated 0.069

Why the small run lost less: the old order moves its scored point by 26 cm, and over one minute the similarity absorbs most of it. An error-free path with that mistake scores 7.9 cm there and 60 cm over the whole walk

## Cause tests made before the mistake was known
- Drift (`diag_ate.json`): refuted. Eleven windows of 60 s, aligned one by one, 0.10 to 0.55 m, median 0.25 m
- Frame spacing (`diag_spacing.json`): refuted, 0.069 m with a frame every 2 s
- Pairing (`diag_pairing_full.json`, a script on a working copy): prediction below 0.30 m **failed**, 0.610 m. All 1,005 images in one model, rotations within 0.08 and 0.13 deg
- Number of features (`labs/ch33/diag_features.py`): COLMAP's `max_num_features` of 8,192 does not limit the stored number, which has a median of 11,466 per image in the full run. Both explanations refuted, setting kept

## Half a pixel (`diag_half_pixel.json`, three small runs per setting, scored as recorded)
All checks passed and all six predictions held. ATE 0.0778 m without and 0.0795 m with the correction (difference +0.0017 m, 99 % interval -0.0012 to +0.0045 m), points' median 9.65 and 9.63 cm. Rotation error 0.057 to 0.042 deg (cam0-cam1) and 0.119 to 0.093 deg (cam0-cam2), mean reprojection error lower by 0.0027 px. The cam0-cam2 baseline moved from 75.7 to 73.7 mm, away from the calibrated 76.7 mm, for a reason that was not tested

## Predictions of the engineering page `01-building-the-reconstruction`
- Verification fails (fewer than 100 inliers) only for pairs turned by more than 60 deg: held (made after a trial run on one place). Every pair turned by less than 30 deg has a rotation error below 0.5 deg: **failed**, one pair at 0.60 deg
- Linear pairing registers cam1 (at least 30 of 39 images) within 0.5 deg of the calibration, with an ATE within a factor 2 of the quadratic pairing: held
- A half-pixel shift changes the camera rotations as computed by hand, within 30 %: held for cam2 (-23 %), **failed** for cam1 (-65 %)
- A free principal point moves by +0.2 to +0.8 px on both axes in every camera: it did not, so the images do not decide
- Normalisation never makes the rotation worse by more than 0.02 deg and improves it by more than 0.1 deg on at least one pair in four: **both failed**
- Points seen under less than 2 deg lie more than twice as far from the survey as points above 10 deg, and no point is below 1.5 deg: held
- Zero distortion fails the rig check or gives an ATE above 5 cm: held. The inverted camera-to-base transform moves the ATE by less than 5 cm and leaves the rig check alone: held. Images upside down register, stay below 1 px and fail the rig check: held; their ATE above 1 m: **failed**, 3 cm. Half-resolution intrinsics: stopped after hours, no result

The page was written again on 23 Dec from the same stored models, with keypoints counted from the centre of the first pixel in the comparison of pairs. The pair at 0.60 deg then has 0.59. New on the page, measured without a prediction: with the principal points of the 20 s model moved by -0.5, 0, +0.5 and +1 px, the rotations against the calibration are 0.078, 0.058, 0.042, 0.029 deg (cam0-cam1) and 0.148, 0.117, 0.085, 0.069 deg (cam0-cam2), so they do not single out half a pixel. With free principal points they are 0.367 and 0.385 deg

## Rig distances (`diag_rig_distance.json`)
Hypothesis: the points shared by two cameras are far away, so noise leaves the distance undetermined. A small adjustment with one fixed transform per side camera, bootstrap over the points. **Not decided**: K2 (the small adjustment gives COLMAP's own distance to 3 mm) failed for cam2.

| | calibrated | COLMAP | all shared points | nearer half | further half | median range |
|---|---|---|---|---|---|---|
| cam0-cam1 | 77.2 mm | 85.1 mm | 83.3 +- 0.9 mm | 80.2 +- 0.5 mm | 129.3 +- 4.9 mm | 42.9 m |
| cam0-cam2 | 76.7 mm | 69.2 mm | 73.3 +- 0.3 mm | 73.7 +- 0.4 mm | 73.0 +- 0.4 mm | 6.0 m |

K1 (noise-free known answer) passed for both. All errors are several times their standard deviation, so noise alone explains neither camera

## Other notes
- The hands-on page uses linear pairing and adds half a pixel to the principal points, the engineering page uses linear pairing and Kalibr's values. The lab's settings are unchanged
- Our own `reconstruct` in `recon3d/multiview.py` adjusts everything after every image. A stretch of 60 s was stopped before it finished
- The full run was planned at one frame per second. It was stopped during feature extraction, before any score, and changed to one frame every 2 s, because the small run's database (1.65 MB per image) put the finer run past the disk space of the lab
- Section 33.5 gives the scores and the rig distances with the lever arm in metres (`diag_lever.json`). The first scores are in Section 33.6 and above
