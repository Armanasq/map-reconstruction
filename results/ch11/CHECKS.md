# Chapter 11: run records

`labs/ch11/survey.py`, records in `survey/smoke` (50 sweeps) and `survey/full` (all 6,828 raw sweeps of Keble College 04). The checks were written before the run.

| Check | Demanded | Full run | Result |
|---|---|---|---|
| B1 | every sweep in the zip read; size = header + 48 B per point + zero padding; no NaN coordinate, no zero range | 6,828 of 6,828, always 4,096 B outside the records | pass |
| T1 | the time in the file name equals the earliest return's time within 1 µs | at most 0.95 µs apart | pass |
| T2 | every return within 0.1002 s of its file's time | up to 0.10247 s; 19 of the 50 smoke sweeps over the limit | **fail** |
| T3 | sweeps 0.1 s apart within 1 ms, apart from counted gaps | 96.0 to 102.2 ms, 710 of 6,827 intervals outside, 682 shorter and 28 longer; no sweep missing | **fail** |
| R1 | share of empty slots and of identical pairs within 0.5 percentage points of Chapter 6 (24.38 %, 95.73 %) | 24.35 %, 95.72 % | pass |

- Cause of T2, tested by `labs/ch11/diag_t2.py` on 50 sweeps: no late slot repeats an azimuth of the sweep's start, so a sweep does not hold more than one revolution. Sweeps start at azimuth 82.05° (once 82.29°). The span equals the interval to the next sweep's start plus 0.21 to 0.30 ms, and those intervals run from 97.7 to 100.6 ms, so the revolution period varies
- T3 is recorded as passed in `survey/full/survey.json`. The code wrote that verdict without testing the limit (found 22 December 2026). `diag_t3/diag_t3.json` holds the check applied as written. The mean interval is 99.73 ms, and first time + 0.1 s × number is 1.83 s late at the last sweep
- Near returns, `labs/ch11/diag_near.py` on 200 sweeps: 42 % of the returns nearer than 0.35 m are in cells of ring and azimuth that have one in at least 90 % of sweeps, all on rings 0 to 5
- Rings of the returns nearer than 0.3 m, `labs/ch11/near_rings.py`, record `near_rings/near_rings.json`: over all sweeps the ring counts add up to the 7,273,504 of the survey, 76.6 % on rings 0 to 5 and 96.8 % on rings 0 to 9
- The shortest of the intervals, 96.0 ms, puts a time computed with 0.1 s per revolution off by 4 ms. The pages had said 2.5 ms, which holds only for revolutions longer than 0.1 s (corrected 23 December 2026)
- The survey counts 396,712,789 returns (48,794 to 75,196 per sweep, median 57,162) in 198,357,993 slots, and 63,837,207 empty slots. 3,197 slots hold one return, the others two
- The empty block, over all sweeps: rings 0 and 1 from 63° to 93° of azimuth and ring 2 from 63° to 81° are empty in 98 to 100 % of sweeps, and in many sweeps the two lowest rings from 60° to 96°. On 400 sweeps, rings 3 and 4 see the ground from 69° on, at a median 2.6 m
- The ROS 2 bag was checked through its `metadata.yaml` only
- A second run from a clean clone of commit `00f89d7` gave five byte-identical result files; 54 tests passed. The answers to the exercises were checked by hand

## Engineering page

Three entries of its first table of predictions were wrong: accounting with the reader's own row count was expected to catch the reader that ignores COUNT and reads to the end, and both accountings were expected to catch an offset one byte too early. The page explains why they do not.
