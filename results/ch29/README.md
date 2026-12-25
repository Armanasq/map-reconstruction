# Chapter 29 records

- `smoke/lio.json`, `smoke/run.json`: `labs/ch29/lio.py --smoke` (600 sweeps, both variants, L1-L4).
- `full/lio.json`, `full/lio_cv.json`, `full/run_*.json`: the full walk, one variant per call, from a clean clone (commit `971cc11`), equal to the first runs. `lio-tum.txt` and `lio_cv-tum.txt` are the trajectories (base frame, TUM); Chapters 30 and 31 read them.
- `diag_l3*.json`: `labs/ch29/diag_l3.py`, the cause test of the first L3 failure.
- L4 on the full run was counted separately: 6,827 sweeps with at least 1,000 returns, 6,827 poses in each trajectory.
- `kb03/`: `labs/ch29/lio.py --seq kb03` on Keble College 03 (lio variant; L1-L3 PASS, ATE 0.379 m over 283 m). Chapter 30 aligns this session to 04.
