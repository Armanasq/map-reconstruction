# Chapter 10: run records

Records in `inventory/` (from `labs/ch10/inventory.py`, commit `9cadfc2`). A run from a clean clone reproduced both result files byte for byte; 52 tests passed. The checks were written before the run.

| Check | Demanded | Found | Result |
|---|---|---|---|
| L1 | "Len" is metres if every path length is within 15 % of it, seconds if every duration is | path within 8.1 % on every sequence, 2.3 % on ten of eleven; durations 71 % to 104 % of it | metres |
| R1 | every ATE of Table 3 for the three released trajectories within 2 cm or 20 % | 32 of 32, 31 within 1 cm | pass |
| V1 | LiDAR at 10 Hz within 1 % | 10.01 to 10.03 Hz, 2,867 to 6,828 sweeps per sequence | pass |
| V2 | each camera at 20 Hz within 1 %, 99 % of cam0's stamps in cam1 and cam2 | 19.85, 19.79 and 19.78 Hz; 99.08 % in cam1, 98.88 % in cam2 | **fail** |

Cause of V2, tested: every interval between images is a whole multiple of 50.0 ms to within 0.13 ms. The cameras dropped 102, 145 and 153 frames. The common grid has 13,620 times, of which 13,254 are present in all three cameras.

Other facts of the files:

- `vilens-slam-tum.txt` and `hba-tum.txt` have about 1 pose per second, 2.7 on Keble 02 and 03
- the COLMAP images are 0.4 m apart on Keble 02 and 03, where the paper says about 1 m
- the reference of Keble 04 holds 17,439 poses for 681 s
- COLMAP's fitted scale is within 0.002 of 1 on nine sequences and 1.0049 on Blenheim Palace 05

The page "Start here: a sweep without labels" was added on 22 December 2026. Its data sheet, on 100 sweeps of each of three recordings:

- ground 1 to 2.5 m below the sensor: 99 (Keble 04), 89 (Keble 03) and 98 (Observatory Quarter 01) sweeps; after levelling with the accelerometer 100, 91 and 100
- head at 10 turns per second within 2 %: 97, 99 and 100 sweeps. In the four sweeps out of range (3,675 to 3,724 deg/s) rings 15, 20 and 30 agree within 0.5 deg/s, and leaving out returns nearer than 1 m changes nothing (`head_speed/`, from `labs/ch10/head_speed.py`). An earlier version compared the excess with the carrier's turning (correlation -0.17). That test was empty: azimuth is measured against the housing, and the carrier turns the housing with it

The split of Section 10.8 was fixed before any reconstruction method had run. The inventory read only trajectories and file lists of the held-out sequences. The answers to the exercises were checked by hand or read from the run.
