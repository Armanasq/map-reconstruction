# Chapter 31 records

- `inject/smoke/`: `labs/ch31/inject.py --smoke` (60 sweeps of Chapter 20's region; J1 and J2 FAIL, J3 PASS). `diag_j.json`, `diag_j1.json`, `diag_j1_200.json`: cause tests of J1 and J2. The full run was not started (J1 open).
- `refine/smoke/inject/`: `labs/ch31/refine.py --smoke --inject` (reference with known errors, 602 sweeps; F1 FAIL, F2 PASS); `poses.npz` holds the truth, injected and refined poses. `diag_f1.json`, `diag_f1b.json`, `diag_f1c.json`, `diag_f1d.json`: cause tests of F1 (H_gauge, H_twist, H_degen refuted; H_cost supported).
- `refine/smoke/lio_cv/`, `refine/full/lio_cv/`: refinement of Chapter 29's lio_cv trajectory.
- All runs on the course machine from a working copy (`dirty` true).
