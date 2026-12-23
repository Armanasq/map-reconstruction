# Chapter 6: run records

Records in `firing/` and `noise/` (from `labs/ch06/firing.py` and `labs/ch06/noise.py`), 342 sweeps, every twentieth of Keble College 04. A run from a clean clone of commit `13dd686` reproduced all four result files byte for byte; 42 tests passed. The column `shrink` of the noise record was added later (commit `c951d74`) and changed no published value. The checks were written before the runs, except where stated.

| Check | Demanded | Found | Result |
|---|---|---|---|
| F1 | every ring within 0.3 deg of its design elevation | up to 0.48 deg; 20 of 64 rings outside | **fail** |
| F2 | 0.6 deg between firings on every ring, at most 600 firings per turn | 0.6000 deg, never more than 600 | pass |
| F3 | firing offsets within 1 us of the manual | within 0.22 us | pass after a correction of the check |
| F4 | the earlier-stamped echo is the nearer in 99 % of pairs that differ by more than 10 cm | all 424,017 pairs | pass |
| N1 | noise at 2 to 10 m, incidence below 30 deg, between 1 and 3 cm | 1.20 cm, 627,965 returns | pass |
| N2 | 3 cm of added noise recovered within 10 % | 3.17 cm for 3.23 cm | pass |
| range of the correction factors | between 0.80 and 1.00 | two are 1.007 and 1.006 | **fail** |

- F1, cause tested: each ring's median elevation is the same to 0.001 deg in every range band, so each ring has one fixed elevation. The tolerance was set without knowing how far a unit departs from its design
- F1 was first written for returns beyond 5 m and changed to 1 m before any result, because the lowest rings of a hand-held sensor see only the ground within 5 m
- F3 first failed on ring 0 alone. The check looked for the latest ring-0 time before t + 1 ns, which equals t in double precision at this epoch, and took the round before
- N1 and N2 in the first full run gave 1.61 cm, and 3.45 cm for 3.41 cm, both passing, with normals of arbitrary sign. The values above were obtained with all normals turned towards the sensor
- Correction factors, cause tested: with 10,000 returns in patches of 373 a factor scatters by 0.009 around 0.997, so a bound of exactly 1 left no room for sampling
- The fall of the noise with range would have been attributed to the estimator if the correction brought 10-15 m to 0.90 or more of 4-6 m. The ratio is 0.76. That correction was wrong, see below

## Every firing once

`noise_copies/`, from `labs/ch06/noise_copies.py`, added on 23 December. `noise.py` left the second copy of identical echoes in the patches, so a patch of 14 records held about 7 measurements and the correction for its size was too small. The new program drops the copies (9,300,954 of 19,433,817 returns). Its rules are in the head of the file. The working tree had uncommitted changes when it ran.

| Check | Demanded | Found | Result |
|---|---|---|---|
| E1 | with the copies left in, all 34 bins of the old record within 0.1 % (counts) and 0.5 % (spread) | within 1e-6 | pass |
| E2 | 1.2 cm planted, the same in both copies, read within 4 % in bins of 10,000 returns and 2 % at 2 to 10 m | 2.5 %, 1.198 cm | pass |
| E3 | 3 cm added, within 3 % | 3.30 cm for 3.27 cm | pass |
| E4 | pairs of returns agree with the corrected value within 3 % | 1.29 cm and 1.30 cm | pass |
| M0 | planted noise and roughness found within 5 %; planted growth found, absent growth not | 1.19 to 1.20 cm and 0.362 cm for 1.2 and 0.35 | pass |
| M1 | constant noise and constant roughness, fitted on half of the walk, predict the other half with 5 % rms and no bin worse than 15 % | 8.7 %, worst 30 % | **fail** |

- M1, cause tested: the two halves differ from each other by 9.8 % without any model, because they pass other surfaces
- Rivals on the same test: noise growing with the smear of the spot 7.7 %, with a power of 1/cos 8.5 %, constant noise without roughness 15.4 %. Roughness beats the last in all resamplings and the other two in 36 and 46 % of them. The exponent of a growth beside the roughness is 0.11, 95 % interval -0.04 to 0.20
- Residuals from the mean plane of 32 survey points in place of the nearest point lower the roughness from 4.5 to 4.3 mm only, so the scatter of single survey points is not its cause
- Range, 10-15 m over 4-6 m below 15 deg, with the limits of the old rule (0.90 and 0.85): on patches of ten returns 0.81 (0.74 to 0.95), from 593 returns at 10-15 m, "not the estimator". By pairs 0.92 (0.88 to 0.96), from 10,619 pairs, "the estimator". Pairs were added after the first full run, with their own known answer (planted 1.2 cm read within 3 %)
- Planted noise that does not change with range reads 0.95 of its 4-6 m value at 10-15 m when the copies stay in and are corrected as in `noise.py`
- The smoke run first failed M0; its 20 sweeps are too few for the tolerance (`diag_planted.json`, 40 new draws). `first_full/` is the first full run, with one draw of unit noise for the correction and without pairs by range

Predictions that failed:

- receiver noise: 19.8 cm predicted at 20 m from the value at 5 m, 0.93 cm measured
- a fixed detection level: walls of different brightness 19 cm apart; the offsets from the survey lie between -2.0 and +3.2 cm
- the change from one range in between to two echoes at steps of 0.3 to 0.5 m: it happens at about 1 m. An earlier version of Section 6.4 had taken the length of the pulse from the closest pair of echoes, 31 cm

The fitted pulse length of 0.45 to 0.70 m and the beam of 0.54 to 0.66 deg come from a Gaussian model with a misfit of 0.12 to 0.14. One earlier edition of the manual could not be obtained. The answers to the exercises were checked by hand or read from the runs.
