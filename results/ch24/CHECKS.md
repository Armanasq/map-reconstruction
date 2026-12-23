# Chapter 24: run records

Records in `rangeerr/` (from `labs/ch24/`). They come from a clean clone of commit `ff32d9d`. The region was cut out again there and had the same sha256 as before (`9aa0b279…6bb87f`), and all twelve result files of the six scripts equal those of the first run byte for byte. The full run was made on a second machine with numpy 2.5.5. The short runs on both machines agree byte for byte, except for the ratio with free poses, which differs by 6e-13. The full run took 18 minutes and 19.3 GB, cutting out the region 5 minutes and 6.5 GB.

| Check | Demanded | Short run | Full run | Result |
|---|---|---|---|---|
| C1 | a known answer with three terms is recovered within 3 standard errors | cannot be computed, rank 2 | cannot be computed, rank 2 | **fail** |
| C1b (added after C1) | made-up residuals on the real geometry: kappa -0.002 and b - c 1 cm within 3 standard errors | pass | -0.00204 (0.00002), 10.02 mm | pass |
| C1c (added after the first cause tests) | known error through the whole program: kappa within 3 standard errors, b - c within 1 mm | pass | -0.00200, 10.03 mm | pass |
| C2 | returns on patches, grazing returns and other returns add up to the region | pass | 19,128,885 + 418,581 + 54,311,939 = 73,859,405 | pass |

Can the question be answered: the standard error of b - c had to be below 3 mm. It is 0.3 mm.

Predictions, both failed:

- three terms can be told apart with fixed poses. Only two combinations can
- free poses raise the variance of kappa and of b - c more than tenfold. They raise it 3,752-fold and 3.1-fold

Causes of the first estimate on real data, kappa = 0.016 (0.004) on the short run's region. Each test had its rule before it ran:

| Test | Question | Result |
|---|---|---|
| `diag_pose.py` | pose error between visits | not supported |
| `diag_plane.py` | missing tilt of the patches | not supported, tilts hold 2 % of the variance |
| `diag_eiv.py` | noise in the regressor | the bias is as predicted, 0.00880 for 0.00878 (short run) and 0.00372 for 0.00374 (full run). Two further criteria on b - c failed on the short run by 0.2 and 0.5 mm and passed on the full run |
| `diag_refit.py` | finding the planes again from the moved returns | supported on the short run. On the full run F1 misses its limit of 1e-9 by 5e-7, and F2 misses because its target was the short run's value. Both stay failed |
| `diag_sides.py` | the miss of F1 | one patch of 4,283 returns seen from both sides, supported |

After these tests the column of kappa uses the range to the plane, and every patch has one position per side. LSQR was replaced by a dense solver after the first full run did not finish.

Not done: the first plan was to calibrate the separation distance and the footprint from edges whose gap the survey gives. That would use the survey for tuning.

The pages compute further results that are not in the records, on a 10 m square and 300 sweeps. The rules were written before the runs:

- a range error of the sensor would give the same b - c on walls and ground. If walls gave less than half of the ground's value, the ground would be the likely source. They do (Section 24.6)
- the slope of the patches' offsets from the survey against the cosine of incidence would equal -(b - c) within 2 standard errors. It does not
- b - c would stay within 2 combined standard errors with free poses if the poses are not its cause. It rose by 3, from 3.5 to 4.1 cm, and did not vanish
- the thickness limit was raised from 1.5 to 2.5 cm after a first run, in which no wall counted as flat

## Ground and walls: three explanations (`surfaces/`, from `labs/ch24/surfaces.py`)

`smoke.json` (60 sweeps), `full.json` (300 sweeps, 637,811 returns, 60 bootstrap draws) and `stability.json`. $d$ is b - c of the ground less that of the walls. The three explanations were raised by a separate check, and K3 compares with its program. The survey is not read.

| Check | Demanded | Short run | Full run | Result |
|---|---|---|---|---|
| K1 (G1) | the fixed fit repeats 4.33 and 1.53 cm of Section 24.6 within 0.05 | does not apply | 4.33 and 1.54 | pass |
| K2 (G2) | made-up constant offset, exact poses: d within 3 standard errors of 0 in all six variants | `sweeps` fails, 0.27 (0.08) cm | `fixed`, `visits` and `range+sweeps` fail, 0.12 to 0.34 cm | **fail** |
| K3 (G3) | d with free poses agrees with 0.58 (0.57) cm | pass | 0.65 (0.67) | pass |
| Power (G4) | made-up ground effect of 2.8 cm found within 2 standard errors | four variants fail by 0.12 to 0.3 cm | all fail, 2.97 to 3.23 cm | **fail** |

Cause of both failures, rule written before the test: the patches are found again in the noisy returns. With the true patches d must fall below 3 standard errors. It does, -0.005 (0.012) cm fixed and 0.026 (0.023) with free poses. Supported. The bias of up to 0.43 cm is small against the 2.8 cm in question.

d on the walk, in cm:

| Free | d | error, from patches | error, from leaving out one visit | without one visit |
|---|---:|---:|---:|---|
| nothing | 2.79 | 0.18 | 0.42 | 2.46 to 3.11 |
| poses per sweep | 0.65 | 0.67 | 0.47 | 0.21 to 0.85 |
| range error | 1.97 | 0.24 | 0.51 | 1.51 to 2.19 |
| both | 2.93 | 0.49 | 0.80 | 2.17 to 3.37 |

Rule for the last row, written after the full run and before `stability.json`: it speaks for the surface only if it exceeds 2 standard errors from the visits, also with other points of the curve. It does, 2.93 and 2.20 against 0.80. The page calls the evidence weak, because it rests on one square and five visits.

Section 24.3: the offset error of 4 mm after one second had to fall within 1 mm of the truth with the true patches if the search for them is the cause. It falls to 0.2 mm.

Comparison with Chapter 6: `predicted_median_without_c_over_cos_m` in `rangeerr.json` leaves out c / cos of the angle, which is unknown and changes with the range. Section 24.6 compared its trend with Chapter 6. That comparison was wrong and is removed.

The rule above that named the ground as the likely source when walls give less than half of its value considered one explanation only. The table of this section replaces that conclusion.
