# Chapter 40: run records

## The lab's pipeline

`labs/ch40/capstone.py` (`capstone/`), with Chapter 29's and 30's labs on Observatory Quarter 01 (`oq01/`).

| Check | Demanded | Result | |
|---|---|---|---|
| L1 to L3 at Observatory Quarter | as in Chapter 29 | smoke run and full run | pass |
| C1 to C4 at Observatory Quarter | as in Chapter 30 | smoke run and full run | pass |
| K1 | the alignment of the reference onto itself is the identity, within 1e-9° and 1e-9 m | both sites | pass |
| K2 | odometry and loop-closure settings are equal at both sites, apart from the sequence name, file names and the sequence's own sweep range | equal | pass |

| Predicted | Measured | |
|---|---|---|
| odometry's ATE at Observatory Quarter below 1 % of the path | 0.358 % | held |
| loop closure does not lower map precision at 10 cm at either site | +0.081 and +0.227 | held |
| the final map loses less than 0.1 of precision at 10 cm against the map from reference poses | 0.153 and 0.189 | **failed** at both sites |

- Survey of Observatory Quarter, `merged-clouds-1cm-no-colour.pcd`: 122,096,566 points of 16 bytes after the header, then 3,893 zero bytes. Open3D reads the same number of points
- Frame of that survey: the reference poses had to lie a median of less than 3 m from it in the right frame and more than 10 m in the wrong one. As stored 1.67 m (90th percentile 1.74 m), with the header's VIEWPOINT rotation applied 7.22 m (24.27 m). The second half of the criterion was **not met**
- Smoke run of the odometry there: ATE 0.287 m over the first 60 s
- The first smoke run of loop closure there exceeded its memory limit of 14 GB while scoring the map, after C1 to C4 had passed. With 24 GB it finished
- Odometry and loop closure at Observatory Quarter and the scoring of both sites were repeated from a clean clone (commit `971cc11`): the odometry is equal byte for byte, the rest to the last digits

## The system of the pages

`labs/ch40/system.py` runs `recon3d/pipeline.py` with its default settings and applies the checks (`system/`). `system/*/result.json` holds all numbers, `run.json` settings and versions, `ARTEFACTS.json` the size and sha256 of the maps and meshes, which are too large for the repository. The runs were made before the code was committed.

| Check | Demanded | Smoke, 20 s: Keble, Observatory Quarter | Whole walk: Keble | Whole walk: Observatory Quarter |
|---|---|---|---|---|
| Y1 | every sweep is a pose or refused, except a first one that begins before the IMU | 200 of 200, 200 of 200, pass | 6,827 of 6,828, pass | 2,893 of 2,894, pass |
| Y2 | returns in the map as counted by a second reader, at most one sweep missing | pass, pass | 40,556,407 of 40,572,304, pass | 16,700,616 of 16,713,005, pass |
| Y3 | the survey against itself scores 1, moved above itself 0 | pass, pass | pass | pass |
| Y4 | the ATE equals that of a second program within 1e-6 m | pass, pass | pass | pass |
| Y5 | smoke: ATE below 3 cm. Whole walk: not lost, and the map from the reference poses has the lab's precision and recall at 10 cm within 0.05 | 0.9 and 1.1 cm, pass | 0.792 and 0.841 against 0.652 and 0.842, **fail** | 0.798 and 0.747 against 0.740 and 0.750, **fail** |
| Y6 | closing loops does not raise the ATE by more than 1 cm | pass, pass | -1.3 mm, pass | +0.6 mm, pass |
| YL | loop closure on two real stretches: at least 3 loops, none switched off, ATE not up by more than 1 cm | 24 of 24, 1.6 to 1.1 cm, pass (Keble) | | |

| Predicted | Measured | |
|---|---|---|
| odometry's ATE below the lab's 0.353 and 1.418 m | 0.059 and 0.070 m | held |
| with loops closed below 0.125 and 0.157 m | 0.057 and 0.071 m | held |
| the final map loses less than 0.1 of precision at 10 cm against the map from the reference poses | 0.030 and 0.050 | held at both sites |

- Cause of the failed Y5 (`labs/ch40/diag_y5.py`, `system/kb04/diag_y5.json`, 1,000 sweeps of Keble): the lab's de-skewing by constant velocity accounts for 97 % of the difference, rule for "cause" 80 % or more. Not repeated at Observatory Quarter. The demand had assumed the same de-skewing in both
- The limits of `check_sensors` (10 degrees, 30 ms) and of `check_poses` (15 %) were set after their spread on real and made-up sweeps had been measured, before the first recorded check used them
- The first scoring at Observatory Quarter was stopped by its limit of 10 GB. `one_per_voxel` now thins the survey in blocks, with the same result (tested on random points and on the 20 s of the hands-on page). The scores of Keble were computed before this change and not again
- Times in `result.json` were taken while other programs used the computer

## Added after a review of the chapter

`recon3d/pipeline.py` changed in three places, and `VERSION` is 2, so stored stages of version 1 are not used again. `check_sensors` refuses to judge when the sensor turns by less than 3 deg/s about a second axis, `score` takes its standard errors from squares of 40 m where it had taken 10 m, and the evidence of every pose holds the least eigenvalue of Section 27.3. No pose and no score changed, only the standard errors: the 20 s of Keble were run again and are equal in every other number. The files in `system/` are those of version 1.

Both whole walks were run again with version 2 from a clean clone on 24 December (`system/clean/`). Every pose, loop, map point and mesh vertex equals the first run to the last bit, and so do all scores. The standard errors, now from squares of 40 m, equal those of `rescore/`. The runs took longer, with other programs on the computer, so the times on the page are those of the first run. On these new runs `rescore.py` gives the numbers of `rescore/` again. Its R2 and the G1 of `evidence.py` were written for the files of version 1 and would have failed on those of version 2, so R2 now compares squares of 40 m and G1 the three columns that both versions have. R2 passes on both walks. G1 was run on the first 60 sweeps of each, where it passes.

| Program and record | Check | Demanded | Result | |
|---|---|---|---|---|
| `limits.py`, `limits/` | N1 | full turning on a made-up walk gives less than 2° and 5 ms | both met | pass |
| | N2 | two programs agree on the median of `check_poses` within 0.05 | 0.521 and 0.526, 0.510 and 0.511 as medians of 20 and of 40 places | pass; the smoke run **failed** at Observatory Quarter |
| `forget.py`, `forget/` | V1 | without forgetting, the poses of the tracker bit for bit, 300 sweeps | equal | pass |
| | V2a | at least 80 % of the neighbours at a second visit are older than 60 s | 96 % | pass |
| | V2b | with forgetting, none is | 0 % | pass |
| | V3 | no sweep refused | none | pass |
| `rescore.py`, `rescore/` | R1 | precision and recall of the four maps as in `result.json` within 1e-9 | equal at both sites | pass |
| | R2 | standard errors with squares of 10 m as stored within 1e-9 | equal at both sites | pass |
| | R3 | the thinned survey has a recall of at least 0.999 at 10 cm | 1.000 at both sites | pass |
| `evidence.py`, `evidence/` | G1 | times, poses and evidence of the whole walks equal version 1 to the last bit | equal at both sites | pass |
| | G2 | the least eigenvalue lies between 0 and 1/3 | 0.006 to 0.095, 0.020 to 0.067 | pass |
| `plain.py`, `plain.json` | A1 | every sweep has a pose, except a first one that begins before the IMU | inertial 6,827 of 6,828 | pass |
| | A2 | the ATE equals that of a second program within 1e-6 m | equal | pass |
| | A3 | smoke: inertial below 3 cm on 20 s | 1.0 cm | pass |

| Rule or prediction | Measured | |
|---|---|---|
| the tracker recognises old places if two visits differ by at least 10 cm with forgetting and at most a fifth of that without | 39.6 and 1.3 cm | it does; another program had given the same numbers before, so this is a repetition |
| loops bring the difference below 5 cm on the trajectory that forgets | 0.3 cm | held |
| the $k$ with the largest F-score at Keble is better than $k=1$ at Observatory Quarter by more than two standard errors | $k=2$, -0.019 ± 0.008 | **failed**: it is worse there |
| no $k$ meets the demands of the site plan at both sites, with the system's poses or the reference's | none at either site | held |
| `inertial.py` alone ends within 2 cm of the tracker's 5.9 cm | 8.2 cm | **failed**, by 0.4 cm |
| `odometry.py` alone gets lost after about 240 s of the walk | 1.7 m on the 20 s from 255 s on | not judged for the whole walk |

- N2 in the smoke run: 0.437 from 6 places against 0.510 from 20. With the same 20 places both programs agree exactly, and 9 % of random draws of 6 places are that far off. The sample was too small. The criterion was not changed
- The limit of 3 deg/s is not what the rule in `limits.py` gives, which is 1. The rule rested on made-up walks, whose noise is about a tenth of the real one. No real stretch turns by less than 5.0 deg/s, so the limit is not tested on real data
- The first run of `rescore.py` at Observatory Quarter gave no standard errors for any $k$, because at $k=10$ the map covers fewer than 10 squares of 40 m. Only that $k$ is now left without one. The verdict did not depend on it
- The second site had been scored before, by the lab's pipeline and with $k=1$ by this system. The choice of $k$ and the demands of the site plan were fixed before any other $k$ was scored there
- `plain.py` ran both odometries over the whole walk at first. The LiDAR-only one became so slow after losing its way that it was stopped at 77 % of the walk, and a second try over 320 s at 76 % of those. The record holds its 20 s from 255 s on
