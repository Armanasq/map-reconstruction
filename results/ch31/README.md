# Chapter 31 records

- `inject/smoke/`: `labs/ch31/inject.py --smoke` (60 sweeps of Chapter 20's region; J1 and J2 FAIL, J3 PASS). `diag_j.json`, `diag_j1.json`, `diag_j1_200.json`: cause tests of J1 and J2. J1 stays failed; its cause is the check itself, which correct code passes in one seed of five (Section 31.4, `fix/`). The full run was not made.
- `refine/smoke/refine.json`, `poses.npz`: `labs/ch31/refine.py --smoke --inject` (reference with known errors, 602 sweeps; F1 FAIL, F2 PASS; the archive holds the truth, injected and refined poses). `diag_f1.json`, `diag_f1b.json`, `diag_f1c.json`, `diag_f1d.json`: cause tests of F1 (H_gauge, H_twist, H_degen refuted; H_cost supported).
- `refine/smoke/lio_cv/`, `refine/full/lio_cv/`: refinement of Chapter 29's lio_cv trajectory.
- All runs on the course machine from a working copy (`dirty` true).
