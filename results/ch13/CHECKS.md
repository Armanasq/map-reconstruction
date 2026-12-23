# Chapter 13: run records

`labs/ch13/floor.py`, records in `floor/smoke` (3 sweeps per map, 200 resamples) and `floor/full` (342 and 341 sweeps, 2,000 resamples). The check was written before the run.

| Check | Demanded | Full run | Result |
|---|---|---|---|
| N1 | two equal maps differ by less than 1.96 paired standard errors, 10 m blocks, in precision and recall at 5 cm | 1.10 and 0.78 | pass, on one pair |

The differences are 0.000647 in precision and 0.000435 in recall.

The engineering page repeats the test on twenty maps from disjoint sets of sweeps:

| Check | Demanded | Found | Result |
|---|---|---|---|
| N2 | at most 10 % of the 190 null pairs beyond 1.96 standard errors | 16.8 % | **fail** |
| N2 | standard deviation of z over the 10 independent pairs between 0.55 and 1.45 | 1.43 | pass |
| N3 | with points taken as independent, more than half of the null pairs beyond 1.96 | 69 % | pass |
| R1 | the spread over the maps within 30 % of the bootstrap's paired standard error | 1.45 times | **fail** |

## Twelve designs

`labs/ch13/replicates.py`, records in `replicates/smoke` and `replicates/full`: twenty maps of 340 sweeps and forty of 50 sweeps, precision and recall at 3, 5 and 10 cm, blocks of 5, 10, 20 and 40 m. The checks were written before the run.

| Check | Demanded | Found | Result |
|---|---|---|---|
| A1, 50 sweeps | maps 0 and 10 with the points and precisions of the hands-on page | 1,339,214 and 1,339,581 points, 0.8790 and 0.8861 | pass |
| A1, walk | scores of maps 0 and 10 as in `floor/full` within 1e-5, bootstrap errors within 5 % | 6e-7; 5.04 % lower for precision with 20 m blocks | **fail** |
| K1 | on made-up maps, the range holds 1 in 90 to 99 % of the studies if blocks are independent; median factor 2 within 10 % if they move in groups of four | 95.8 % and 1.98 | pass |
| N4 | the factor 1.45 lies in the 95 % range of every design | outside six of twelve | **fail** |

- A1: `labs/ch13/diag_a1.py`, record `diag_a1/diag_a1.json`. The cells are not the cause: the first lab's own bootstrap gives its errors again on them, to 0.02 %. Against 400,000 draws the closed form is 3.4 % too small with 67 blocks of 20 m, 1.0 % with 10 m, 0.1 % with 5 m, and the 2,000 draws of the first lab were 1.7 % too large. The test of this explanation demanded at most 3 % and also failed
- The scores and the spreads do not use the closed form. The factors of the 20 m blocks may be about 3 % too large

## Later chapters with 40 m blocks

`labs/ch13/places.py`, record `places/places.json`: with 10 m blocks four differences of Chapters 16 and 18 have the published errors (P1, pass). With 40 m blocks the standard errors depend on where the grid starts:

| Difference | value | 10 m | 40 m | value in 40 m errors |
|---|---:|---:|---:|---:|
| trimmed Poisson − points, precision, one vote per voxel | −0.025 | 0.009 | 0.019 to 0.023 | 1.1 to 1.3 |
| the same by area | +0.048 | 0.008 | 0.015 to 0.020 | 2.3 to 3.2 |
| weights cos² − equal, precision | −0.0062 | 0.0020 | 0.003 to 0.007 | 0.8 to 2.0 |
| weights cos² − equal, recall | +0.0063 | 0.0012 | 0.0014 to 0.0027 | 2.3 to 4.4 |

The four squares of Chapter 18 hold only 4 to 8 blocks of 40 m, so its errors are rough.

## Other

- Cause of R1, tested on the engineering page: half of the variance comes from correlation between 10 m blocks
- The run record of the lab lists the survey as its only input. The lab also reads `gt-tum.txt` and `lidar-clouds.zip`
- A run record marked dirty has not been reproduced from a clean clone. `grep -rl '"dirty": true' results --include=run.json` lists those of the version at hand; `replicates/` is one of them
- A second run from a clean clone of commit `2997567` gave byte-identical smoke and full files; 59 tests passed. The bootstrap is tested against known answers in `tests/test_ch13.py`. The answers to the exercises were checked by hand
