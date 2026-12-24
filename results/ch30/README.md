# Chapter 30 records

- `smoke/cv_smoke1/`: the first smoke run of `labs/ch30/loops.py` on Chapter 28's cv trajectory (first 300 s), before the known-inlier fix (C2 and C3 FAIL).
- `smoke/cv/`, `smoke/lio/`: smoke runs after the fix, on Chapter 28's cv and Chapter 29's lio trajectories. `loops.npz` holds keyframes, candidates, verified loops and the GNC poses; the hands-on page reads `smoke/cv`.
- `full/lio/`: the whole walk on the lio trajectory (`gnc-tum.txt` is the corrected trajectory). `full/cv/`: the whole walk on the cv trajectory.
- `diag_c2.json`, `diag_c3.json`, `diag_c3b.json`: cause tests of C2 and C3 (rules in the scripts' docstrings).
- `sessions/smoke/vilens-slam/`: `labs/ch30/sessions.py --smoke` on the dataset's VILENS trajectories (S1-S3 FAIL). `sessions/smoke/gt/` and `diag_s2.json`: its cause test on the reference trajectories.
- `sessions/{smoke,full}/lio/`: the same with each session's own LiDAR-inertial trajectory (`../ch29/kb03/lio-tum.txt`, `../ch29/full/lio-tum.txt`). `diag_s1.{smoke,full}.json`: the cause test of S1.
- `error_split.json`, `claimed.json`: `labs/ch30/error_split.py` and `claimed.py`, computed from the stored trajectories and loops.
- The runs in `smoke/lio`, `smoke/cv`, `full/` and `sessions/` were repeated from a clean clone of commit `971cc11` on the course machine. `smoke/cv_smoke1/` is from an older version of the code, in a working copy (`dirty` true).
