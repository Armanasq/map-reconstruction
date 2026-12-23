# Chapter 38: run records

## Smoke run (every 20th sweep)
K1, K2 and K3 pass, no warnings. A first attempt stopped before K2 at a fault in the search for the cube's place, log in `smoke_1`.

## Full run (maps from every 2nd sweep, tested by every 5th)
K1, K2 and K3 pass, no warnings.

Predictions written before the first run:
- the rule finds at least 80 % of the walkers' voxels. Held, 99.0 %
- it accuses at most 2 % of the voxels the survey confirms. **Failed**: 5.5 %
- the count filter finds more of the walkers. **Failed**: 98.6 %
- the count filter accuses more of the survey. Held, 11.0 %
- the sessions differ more from each other than the halves of 04. Not answerable: the limit was a detectable difference of 1 percentage point (2.8 standard errors), the smoke run gave 1.004 and the full run would have needed 2.0

The lab uses the rule with one beam. The version that also asks the beam on the other side was added to the pages after the lab had been run.

## Pages
| Part | Known answer | Result |
|---|---|---|
| one pair of sweeps, points on the returns moved by -1, 0 and +1 m | through, confirmed, hidden | 430 of 430 each |
| Open3D's rays in a box with a pillar | the same three answers | 100.00 % |
| planes of random orientation, points at the azimuth of the beams | never "through" | one beam 1,132 of 229,646 wrong, both sides 0 |
| the same planes, points anywhere in the pixel columns | never "through" | both sides **fail**, 167 of 231,065; four beams 0 |
| one beam against the lab's program, 60 sweeps | the same answers | 2,124,015 of 2,124,015 |

Found while writing: beside a lawn a single beam gives a false "through" from a distance that follows from the height of the sensor and the spacing of the rings (Section 38.1). The rule that asks both sides was written for this reason. On one real pair it lowers the answers "through" on the ground from 198 to 9.

## Corrections after an independent check (23 December)
1. The page said that two rings can never both end beyond a point of a plane, and its test agreed. The test, and the one in `tests/test_change.py`, had placed all points at the azimuth of the beams. With points anywhere in the pixel columns both rings are wrong 167 times in 231,065 answers, always at angles under 15° to the plane. The proof needs the point to lie between the beams. `ask_four` asks both rings in two columns so that it does. The tests now place the points anywhere and give every ring its own phase.
2. The version with both sides had been judged on the minute it was written on. `labs/ch38/minutes.py` counts on nine others (`minutes/`).

| Rule | Accused of 8,065,701 returns that stayed, nine minutes |
|---|---|
| one beam | 4.93 % |
| both sides | 0.80 % |
| four beams | 0.23 % |
| four beams, the next column on the wrong side (control) | 0.43 % |
| fewer than 3 sweeps | 18.8 % |

- M1, the minute of the page comes out with the numbers stored there: pass
- M3, written before any of the nine was judged: four beams accuse at most 0.8 times as many as both sides, and the median loss on the walker is at most 5 percentage points: pass, 0.28 and 3.2. The largest loss is 12.6
- predicted, both sides accuse fewer than one beam in every minute, and four beams fewer than the control: held in all nine
- three minutes of the first list ran past the end of their recordings and were replaced before they were judged. After three minutes had been judged, the number of the walker's returns with an answer was added to the record, and the three were run again with the same counts
- no warnings
3. The records of the lab give 5.5 % as the share of the voxels that the survey confirms. Of all voxels without a walker the rule accuses 11.6 %. The pages now name both.

Not repeated from a clean copy of the repository.

## Why Section 38.2 flags less than 1 % and the lab 7.5 to 10.8 % (23 December)
One square of 25 m, the 03 map tested by 04. Choices of the page and of the lab exchanged one at a time.

| Rule | 40 sweeps in the map, 40 in the test (page) | every 2nd sweep in the map, every 5th in the test (lab) | the lab's own record |
|---|---|---|---|
| two rings | 0.49 % | 0.80 % | |
| one beam | 5.39 % | 5.47 % | 5.49 % |

The factor is the rule. The recomputed map had to hold as many voxels as the lab's record, 138,783. It held 138,712: **failed**. Two sweeps of 03 without a pose at the middle of the sweep had been left out, and with them the count is exact. The shares above are those without the 71 voxels.

## Level ground and a leaning sensor (23 December)
Section 38.1 had named the lawn among the surfaces on which two rings can both be wrong. On level ground under an upright sensor the range does not depend on the azimuth. Simulated ground 1.9 m below the sensor, points at 2 to 30 m: no false "through" with two rings at a lean of 0, 2, 5, 7 and 10°, 52 of 170,878 answers at 15°. The LiDAR in Keble 04 leans by 5.5° in the median and 9.8° at the 90th percentile.

## Known answers of the lab (K1 to K3)
| Check | Result |
|---|---|
| K1: a room with known walls, points halfway, on the walls and behind them | every tested point as expected |
| K2: a cube of 1 m put into the 03 map, seen through by 04 | 15,002 of 15,002 points tested, 99.2 % flagged |
| K3: returns stored in the voxels against returns read | 35,774,823 in both; no voxel counts more sweeps than the 3,414 used |
