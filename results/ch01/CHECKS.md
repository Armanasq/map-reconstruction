# Chapter 1: run records

All values are in the JSON files of this folder.

## Data run (`stats.json`, all 6,825 sweeps with a reference pose)
- S1 to S4 pass
- S3, first form: one sweep within 2.5 cm of the survey. Failed at 2.55 cm. The limit came from a value pooled over 20 sweeps, while the single sweeps have medians of 1.2 to 13.5 cm. Replaced by the pooled form, returns at 2 to 10 m of 20 sweeps, which passes at 2.11 cm
- The whole walk fused into 5 cm cells (`stats.json`, `diag_accum.json`): 23.7 million cells, 23.6 million inside the crop of Figure 1.1. Cells hit by one to four returns hold 13 % of the returns and make up 61 % of the cells, and lie a median 5 to 8 cm from the survey. The survey in Figure 1.1 is drawn with 15.4 million points, one per 4 cm cell

## Figure 1.2 (`facade.json`, `diag_facade.json`)
- F1, the mesh lies no farther from the survey than the returns it was built from. **Failed**: 3.58 cm against 2.57 cm on all sweeps. On one sweep in ten it passed, 2.55 cm against 2.60 cm. A second run gave the same numbers to the last digit
- Cause (`labs/ch01/diag_facade.py`), vertices split by the occupancy of their cell, medians over distances up to 50 cm:
  - 61 % in occupied cells, median 2.07 cm
  - 39 % in cells that rays passed through more often than they ended in, median 10.9 cm; 18 % of these have no survey point within 50 cm
  - of all vertices with no survey point within 50 cm, 82 % lie in front of the door between 0.3 and 2.2 m above the ground, and 91 % lie in cells with free-space evidence

## Figure 1.5 (`sweep.json`)
- First form of the known-answer test: the motion of each return bounded with one velocity for the whole sweep. Failed for 7 % of the returns of sweep 2818, whose turning rate is 64 deg/s in the first 50 ms and 31 deg/s in the next. The test now uses the poses themselves, and every return stays within the bound
- Sweep 2818 turns 4.75 degrees, the turn closest to the 95th percentile. Medians to the survey with one pose and with a pose per return: 22.8 and 7.3 cm at 20 to 40 m, 44.3 and 5.7 cm at 40 to 60 m

## Sweep 5029 (`diag_sweep5029/`, limits set before each run)
Median 13.5 cm from the survey. Of the neighbours measured, every sweep from 5020 to 5070 reads more than 10 cm, up to 18.8 cm at 5055. Compared with the ordinary sweeps 4670 and 5388, against the full survey:

| Explanation | Measured on sweep 5029 | Needed | Verdict |
|---|---|---|---|
| the sweep is misplaced | a rigid fit to the survey changes the median from 13.5 to 13.8 cm | below 3 cm | refuted |
| the survey is thin there | 68 % of the returns match a thinly covered survey point (5 % in the other two); the rest read 3.8 cm | the rest below 3 cm | not supported |
| the well covered patches are rough, not surfaces | 3.4 cm on planar patches | below 3 cm | not supported |
| the survey has no surface where the ray ends | true of 43 % of the returns (2 % in the other two); the rest read 5.5 cm | 50 % and below 3 cm | not supported as the whole cause |

More than 1 m below the sensor, on the ground around the walker, 66 % of the returns have no survey point within 10 cm of their ray, and the returns without a surface read 65 cm. Over the 18 neighbouring sweeps the median rises and falls with that share (rank correlation 0.99).

## Reproduction
A run in a fresh copy of the repository, with a new environment, reproduced every number of Sections 1.1 to 1.7 to the digits shown. The exercise answers were checked by hand.
