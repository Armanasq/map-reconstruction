# Chapter 41: run records

`labs/ch41/protocol.py`, record `protocol.json`. Criteria were written before the first run.

| Check | Demanded | Result | |
|---|---|---|---|
| P1 | VILENS-SLAM on Keble College 04 gives the published 0.16 m | 0.155 m | pass |
| P2 | a constructed trajectory gives the error calculated by hand | equal to 4e-15 m | pass |
| P3 | every variant except C scores the same number of poses | equal | pass |

The wording of P3 should also have excepted variant D, which scores the reference's times. The code leaves both out.

| Predicted | Measured | |
|---|---|---|
| the ranking of the five trajectories is the same under every statistic | the median exchanges the LiDAR-inertial trajectory and its loop-closed version | **failed** |
| alignment on the first pose more than doubles every LiDAR-only error | constant-velocity odometry 29.8 to 44.3 m | **failed** |
| blocks of 60 s leave the difference from VILENS-SLAM at Keble undecided | 2.8 standard errors | **failed** |

- Table 3 of the dataset paper, tolerance 0.01 m fixed beforehand: 31 of 32 numbers with interpolated reference poses, 32 of 32 with the pairing of the authors' scripts
- The functions of the hands-on page give the same 35 scores as the lab, to rounding
- The control of the map table: Chapter 17's R1 failed at the fifth decimal (recall 0.9045213 against an expected 0.90450, a copying error). R1b, added afterwards, compares with Chapter 16's record

## The comparisons of Section 41.2, computed again

`labs/ch41/compare.py`, record `compare.json`. A review had measured the first three rows before, so only the simulation is blind. The verdicts above stay.

| Question | Rule, written before the run | Result |
|---|---|---|
| R1: the published numbers come out again | 0.957 and 1.052 m, −0.029 and +0.094 m within 1 mm | pass |
| the error bar at Keble with both trajectories aligned again in each draw | reported beside the one with a single fit | 0.0131 instead of 0.0105 m with blocks of 60 s: 2.2 standard errors, 95 % of the draws from −0.045 to +0.004 m. Blocks of 30 s give 2.5, of 90 s 1.9. Student's limits for the number of blocks are 2.07, 2.20 and 2.36 |
| which of the two error bars is right, on made-up errors with a correlation of 20 s (400 repetitions) | too small if below 0.9 of the true scatter | both are too small, 0.79 with one fit and 0.80 with refitting. The few blocks are the larger fault. With Student's limit and refitting a test at 5 % rejects in 8 % of the cases without a difference, with one fit and the limit 1.96 in 12.5 % |
| HBA against VILENS-SLAM, by walk and by site | reported side by side | 9 of 11 walks, signed-rank p = 0.042. By site 3 of 4, p = 0.25, and no result of four sites can go below 0.125 |
| do the first 30 s explain the larger error of the kept poses on Blenheim Palace 05? | yes if they explain at least two thirds of the rise | no: 32 %. The kept poses are also worse in the rest of the walk, 0.88 against 0.81 m |
| could the kept poses there be the worse ones by chance? | added 23 December for Section 41.1, no rule beforehand | the pattern of kept poses moved along the walk (keeps its runs): 0.945 ± 0.072 m, 11 of 338 positions reach 1.051 m. Single poses drawn at random, the earlier test, gave 0.6 % and ignored that the kept poses come in runs |

The third failed expectation in the table above, "blocks of 60 s leave the difference undecided", had been judged with the single fit. With refitting the difference lies on the limit.
