# Chapter 14: run records

`labs/ch14/deskew.py`, records in `deskew/smoke` (20 sweeps, 10 VILENS clouds) and `deskew/full` (all 6,828 sweeps, 724 clouds). Criteria were written before the first scored run.

| Check | Demanded | Full run | |
|---|---|---|---|
| D0 | synthetic wall, base at 1.2 m/s and 45° per second: a pose per return recovers every point to 1e-9 m | 5.3e-15 m (one pose per sweep: 0.453 m) | pass |
| G1 | the sweep grids hold 396,712,789 returns in 198,357,993 occupied slots, none with more than two | equal | pass |
| G2 | modelled beam within 0.1° and modelled time within 0.2 ms of the first echo for 99 % of occupied slots, scored on slots the fit did not see | 0.009°, 0.108 ms | pass, failed first |
| D2 | median distance to the VILENS clouds at most 10 mm, and closer than one pose per sweep on 90 % of clouds | 4.50 mm, 99.7 % | pass |
| V1 | precision at 5 cm above one pose per sweep by more than 1.96 standard errors | +0.136, 23.4 standard errors | pass |
| V2 | the same against time stamps 50 ms late | +0.253, 31.0 standard errors | pass |

- G2 failed on the first 20-sweep run with a time error above 1 ms at the 99th percentile. The model was a straight line of time against azimuth. `labs/ch14/diag_g2.py` found four missing effects on sweeps 1000, 3000, 5000 and 6000. The model was rebuilt with them, the criterion left unchanged, and scoring on unseen slots added
- The rule for the setting: the method with the lowest median on both measures (consecutive sweeps, VILENS clouds), and a pose per return if they disagree. On 20 sweeps they disagreed (10 bins, pose per return). On the full sequence both gave the pose per return
- For 25 of the 724 clouds, stamped exactly at the start of a sweep, the lab compared with the sweep before the right one. The record was not recomputed
- The lab and the later chapters interpolate the stored poses by slerp. The gyroscope-shaped poses of Section 14.2 came later, and no record was recomputed with them
- A second run from a clean copy of commit `10a2164` reproduced both outputs exactly

## Pages written after the lab

- Engineering page: the expectations about interpolation (screw against separate below 0.5 mm: held; spline cutting the miss by less than half: wrong, it cut it to less than a third) and the first two about the effect on the map (gyroscope better than slerp by more than 1.96 standard errors and more so with range; 10 Hz costing slerp more than the gyroscope gains at 20 Hz: both held) were written after trial runs on the same data. The third, 10 Hz with the gyroscope within 0.002 of 20 Hz, was blind and held (0.8325 against 0.8326)
