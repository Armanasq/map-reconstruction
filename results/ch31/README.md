# Chapter 31 records

- `inject/smoke/`: `labs/ch31/inject.py --smoke` (60 sweeps of Chapter 20's region; J1 and J2 FAIL, J3 PASS). `diag_j.json`, `diag_j1.json`, `diag_j1_200.json`: cause tests of J1 and J2. J1 stays failed; its cause is the check itself, which correct code passes in one seed of five (Section 31.4, `fix/`). The full run was not made.
- `fix/repeat.json`: `labs/ch31/repeat.py`, the study repeated over 20, 20 and 10 draws at 1, 2 and 4 cm (K0, K1 PASS). `fix/left_over.json`: `labs/ch31/left_over.py`, what the refinement leaves, from `fix/refine_inject_poses.npz`.
- `refine/smoke/refine.json`, `poses.npz`: `labs/ch31/refine.py --smoke --inject` (reference with known errors, 602 sweeps; F1 FAIL, F2 PASS; the archive holds the truth, injected and refined poses). `diag_f1.json`, `diag_f1b.json`, `diag_f1c.json`, `diag_f1d.json`: cause tests of F1 (H_gauge, H_twist, H_degen refuted; H_cost supported).
- `refine/smoke/lio_cv/`, `refine/full/lio_cv/`: refinement of Chapter 29's lio_cv trajectory.
- The runs in `inject/smoke/` and `refine/smoke/` are from a clean clone of commit `971cc11`. `refine/full/lio_cv/` is from a working copy (`dirty` true), and `refine/full/lio_cv_clean/` holds the scores of its repeat from a clean clone, which are the same.
