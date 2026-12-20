# Chapter 28 records

- `smoke/odom_{none,cv,cvi,oracle}.json`, `smoke/run_*.json`: `labs/ch28/odom.py --smoke` (600 sweeps), one variant per file. The oracle smoke was run again on the final code (after its fallback for sweeps outside the reference); the others were run with the same code.
- `smoke/kiss.json`, `smoke/run_kiss.json`: `labs/ch28/kiss.py --smoke` (KISS-ICP 1.3.0).
- `full/odom_*.json`, `full/kiss.json`, `full/run_*.json`: the whole walk (6,827 sweeps), on the course machine from a working copy (`dirty` true). `*-tum.txt` are the trajectories (base frame, TUM); Chapters 29 to 31 read them.
- O3 on the full runs was counted separately: 6,827 sweeps with at least 1,000 returns, 6,827 poses in each trajectory.
- `diag_iters.json`, `diag_iters100.json`, `diag_freeze.json`: the cause tests of the smoke run's iteration cap (H1 refuted, H2 refuted, frozen correspondences supported).
- `diag_turns.json`, `diag_offset.json`, `diag_gyro.json`: the cause tests of the full run's jumps (fast turns refuted, clock offset refuted, the gyroscope places the rotation error in the odometry). The oracle full run refutes de-skewing (`full/odom_oracle.json`).
