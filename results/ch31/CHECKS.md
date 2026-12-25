# Chapter 31: checks and run records

A failed check stays failed. None has been waived.

## Injected pose error (`labs/ch31/inject.py`), 60 sweeps

| Check | Criterion | Result |
|---|---|---|
| J1 | mean squared displacement at s = 2 cm within 2 % of 3 s² + 2 σ² E\|p − c\|² | ratio 0.8082: FAIL |
| J1b | the same ratio, mean over 400 new seeds, within two standard errors of 1 (`diag_j1c.py`) | 0.999 ± 0.004: PASS. An error of 10 % planted in the rotation term misses by 18 standard errors |
| J2 | per-sweep translation std within 5 % of s, lag-1 autocorrelation < 0.05 (white) and > 0.95 (slow) | FAIL |
| J3 | every setting fuses the same returns | 1,121,370 at every setting: PASS |

- J1, `diag_j1.py`: 200 other seeds give a mean of 1.012 ± 0.006. The run's own ratio is just below their 1st percentile, 0.8083, which by the rule set for that test excludes chance as the explanation. The scatter calculated by hand is 0.085. J1 passes right code in about 20 % of runs
- J2, `diag_j.py`: over all 6,828 sweeps the standard deviations are 0.0199 to 0.0202 m (white) and 0.0200 m (slow), and the lag-1 values below 0.01 and 0.990 to 0.992
- Median vertex error of the TSDF: 6.6 mm at s = 0, 18.4 mm (white) and 24.1 mm (slow) at 2 cm
- Smallest paired difference in precision that the region can show in one draw at 2 cm: about 0.02. This one number was used for every size and does not fit every row; the repetition below gives a limit per row. The loss at 0.5 cm was expected near 0.006 and is not detectable

Predictions made before the run:

| Prediction | Result |
|---|---|
| Precision falls with s for every method and both kinds | held |
| Slow errors cost less than white ones of the same size | failed for both distance fields (−0.132 against −0.058 at 2 cm). For points they cost less, beyond the standard errors only at 4 cm |
| The Huber TSDF loses less than the plain mean under white errors | failed, equal to 0.001 |

The table comes from one draw of the errors per kind. Its slow errors were scaled over all 6,828 sweeps and had 1.10 cm instead of 2 cm in the 60 sweeps used, so it does not compare the two kinds at equal size.

### Repeated over draws (`repeat.py`, `fix/repeat.json`)

Every draw is scaled to exactly s and 0.1° per cm of s over the 60 sweeps. 20 draws at 1 and 2 cm. 20 were planned at 4 cm as well. This number was reduced to 10 during the run, for running time, after the results of two draws had been seen.

| Check | Criterion | Result |
|---|---|---|
| K0 | the first run's draw without the new scaling gives its precision exactly | largest difference 0.0: PASS |
| K1 | realised sizes equal the stated ones to 1e-9 | PASS |

Precision at 5 cm, mean ± scatter of the draws. The limit is the 97.5 % point of Student's t times the standard error of the paired difference. The rule written before the run also asked for a difference of at least 0.02.

| | s | white | slow | slow − white | limit of the row | differs by the rule written before |
|---|---|---|---|---|---|---|
| TSDF | 1 cm | 0.988 ± 0.001 | 0.979 ± 0.010 | −0.009 | 0.005 | no; above the limit of its row |
| TSDF | 2 cm | 0.922 ± 0.003 | 0.854 ± 0.031 | −0.067 | 0.015 | yes |
| TSDF | 4 cm | 0.701 ± 0.012 | 0.552 ± 0.053 | −0.150 | 0.044 | yes |
| points | 1 cm | 0.973 ± 0.002 | 0.975 ± 0.008 | +0.002 | 0.004 | no |
| points | 2 cm | 0.880 ± 0.005 | 0.884 ± 0.028 | +0.004 | 0.014 | no |
| points | 4 cm | 0.629 ± 0.014 | 0.624 ± 0.081 | −0.005 | 0.061 | no |

- Slow errors, TSDF minus points: +0.004 (limit 0.001), −0.029 (0.011) and −0.072 (0.043) at 1, 2 and 4 cm
- Explanation by the density of the points (weight 1 / returns in the 10 cm voxel): not supported. The TSDF still differs from the weighted points by +0.061, +0.126 and +0.092. The cause is open
- The limits cover new draws of the errors on these 60 sweeps, not other places

The run over all sweeps has not been made.

## Refinement (`labs/ch31/refine.py`), 602 sweeps with known errors

| Check | Criterion | First version | Corrected, synthetic | Corrected, real |
|---|---|---|---|---|
| F1 | median position and rotation error ≤ half of the injected | 3.02 to 4.65 cm, 0.302 to 0.150°: FAIL | 3.03 to 0.34 cm, 0.300 to 0.020°: PASS | 3.02 to 2.51 cm, 0.302 to 0.124°: FAIL |
| F2 | every pose refined | 602 of 602: PASS | | |

- First version: ATE 0.034 to 0.058 m, thickness 47.3 to 33.2 mm, median step 4.8, 2.2 and 1.6 cm in the three rounds
- Corrected, real: ATE 3.4 to 1.8 cm, thickness 39.7 to 19.8 mm. The reference poses give 23.0 mm with the same straightening (`thickness_reference.py`, `fix/thickness_reference.json`)
- What is left in the corrected, real run (`left_over.py`, `fix/left_over.json`; known answers: the recorded medians, held): 2.51 cm and 0.124°, after one common motion 2.09 cm and 0.114°, correlation between sweeps 0.1 s and 1 s apart 0.98 and 0.97. The first version: 4.65 cm, after one common motion 4.42 cm, correlation 0.10 and 0.28. The injected errors: 0.05 and -0.02
- Section 31.2, 200 sweeps, independent errors of 2.88 cm and 0.26°, three rounds: uniform motion 2.38 cm and 0.11°, turning from the gyroscope 0.69 cm and 0.10°, the reference's own motion 1.03 cm and 0.08°
- Explanations of F1: `diag_f1.py` (common motion: 4.08 cm, 3.29 cm with one alignment per 10 s), `diag_f1b.py` (de-skewing by the noisy poses, about 0.28 m/s and 2.8°/s: 4.62 cm), `diag_f1c.py` (weak directions: 3.51 cm, weakest translation eigenvalue 0.74 of the strongest in the median), all refuted. `diag_f1d.py` (start at the reference: 4.38 cm and 0.139°, thickness 36.9 to 33.1 mm), supported
- Synthetic scene: `diag_f1e.py` (3.02 to 3.45 cm with the first version), `diag_f1g.py` (one change at a time)
- `diag_floor.py`: with every return's true position known, the rigid pose that best fits a sweep straightened under uniform motion lies 2.8 cm from the true pose, and 0.9 cm if the reference trajectory is smoothed over 0.1 s. The test cannot tell hand motion from noise of the reference
- `diag_judge.py`: the survey as the judge between refined and reference poses, Section 31.5

## Refinement of a whole walk

First version on Chapter 29's `lio_cv`, 6,827 poses, three rounds, 5 h 27 min, median step 3.7, 2.0 and 1.4 cm. On its first 60 s: ATE 0.046 to 0.060 m, thickness 36.9 to 31.7 mm, precision at 10 cm 0.791 to 0.837.

| Prediction | Result |
|---|---|
| The thickness falls by more than half of the difference to the reference, 13.4 mm (57.4 against 30.6 mm) | failed, 8.0 mm |
| The ATE changes by less than 10 % | held, +1.2 % |

The run was made from a working copy with uncommitted changes (`dirty: true` in `run.json`). On 25 December it was repeated from a clean clone (`refine/full/lio_cv_clean/`). All 6,827 refined poses equal those of the first run to the last bit, and so do all scores. It took 7 h 26 min. Records: `refine/{smoke,full}/lio_cv/`.

Corrected version on Chapter 30's loop-closed trajectory, 6,827 poses, five rounds, 38 h from start to end on a shared machine, with several pauses. Median step 1.6, 1.0, 0.8, 0.6 and 0.6 cm. The predictions were made before it started:

| Prediction | Result |
|---|---|
| The median thickness falls below the 30.6 mm of the reference poses | failed, 39.0 to 31.6 mm |
| Precision at 5 cm is higher than before the refinement | held, 0.255 to 0.270 |
| The ATE stays within 10 % of 0.125 m | held, 0.126 m |

- The scores before the refinement are those of Chapter 30's record (`ch30/full/lio/loops.json`, `gnc`), to 1e-6 in precision and recall
- `thickness_reference_full.py`: the reference poses with sweeps straightened by the gyroscope give 31.1 mm, so the first prediction fails on this scale too. Known answers met: 38.96 and 31.64 mm again
- Records: `refine/full/gnc_fixed/`, made from a clean working copy

## Not done

- The injected-error study with all sweeps
- Plane adjustment beyond 20 sweeps, and with edges
