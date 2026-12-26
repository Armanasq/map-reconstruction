# Chapter 25: checks and run records

Lab: `labs/ch25/passes.py`. Checks, prediction and decision rule stand in its docstring and were written before the runs they judge.

## Known answers
- K1, simulated room with six people walking, 7.3 million beams: at least 99 % of the mesh area more than 15 cm from every wall is removed, and 99 % of the area within 5 cm of a wall stays. **Failed**: 98.79 % removed, 100 % kept. Cause (`labs/ch25/diag_room.py`, `passes/room/diag_room.json`): 99.2 % of the area left was met by fewer than 3 beams, mostly by none. The rule was not changed. The count of 10 updates removes 66.9 % of the same area and keeps 98.4 %
- K2, the curtain in that room, which stops 40 % of the beams, reads 0.4 within 0.03 over more than 100 elements with 100 beams. **Failed**: only 52 elements had 100 beams. Their median is 0.387
- K2b, added after K2: the same curtain with 4 million beams aimed at it. Passes: median 0.399 over 2,021 elements, 94.9 % of the 95 % intervals hold 0.4

## Block of 10 m (`passes/smoke/`)
- R1, the scores of the count agree with an earlier program of ours to 1e-5: **failed** in the first run, 0.928389 and 0.920417 against 0.928322 and 0.920435 (`passes/first_block.json`). Cause (`labs/ch25/diag_repro.py`): another seed for the sample points. Storing the positions in 64 bits instead of 32 changes nothing. With the earlier seed all digits agree, and the check passes since
- A1, the first echoes read equal a second count, 194,214,405, and no more beams stopped than were cast: passes
- A2, no warning and finite scores: passes

## Two regions of 50 m (`passes/region1/`, `passes/region2/`)
Decision rule, written before any region was scored: the passes improve on the count if the gain in F1 with every sweep and 10 updates is above two standard errors in both regions.
- Region 1: +0.74, standard error 0.14. Region 2: +0.67, standard error 0.15. The rule is met
- Prediction for region 1: +0.5 points (-0.5 to +2), precision up by at most 0.02, recall down by at most 0.01. Held: +0.74, +0.0155, -0.0003
- Smallest effect that was expected to be detectable: 1.2 to 1.7 points, computed with errors of 0.44 to 0.6. The errors came out three to four times smaller
- R1 on region 1, the curves agree with Chapter 18's weights run to 0.003: passes. A1 and A2 pass on both regions
- Region 1 had been scored in Chapters 18 and 20 before, region 2 had not been scored with a least count. No setting was changed after either

All runs were repeated from a clean copy of commit dd0a98b, and every score and difference came out the same in every digit. The records here are those of the repeat. The commit after it changes only which threading library starts the count, and the block gives the same values with it.

## Not carried out
The fit of Chapter 22's full model to the walk. It rested on Chapter 23's B3 and B4, which failed.
