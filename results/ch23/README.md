# Chapter 23 records

- `smoke.*`, `smoke_truth.*`, `full.*`: `labs/ch23/batch.py` (generator 1) from the default start, the truth start (cause test) and the full scene. Run on a second machine (Python 3.12, numpy 2.5.5) from a copy that was not a git clone, so `commit` is empty; its `labs/ch23/batch.py` and `fast.py` were byte-identical to commit 70b4b06 (md5 6efa51ac… and 702d4e51…).
- `diag_b2.full.json`: `labs/ch23/diag_b2.py`, the cause test of the full run's B2 failure.
- `smoke_helios.*`: generator 2 (HELIOS++ events), smoke scene, 150 iterations, on the course machine.
- `fix/`: records of the repair of 22 December. `dof_*`: the corrected noise count. `continued_*`: the search continued from the old smoke fit. `default_start_with_search.json`: the smoke scene from the default start. `second_scene_with_search.json`: the same settings on a scene with another seed (CH23_SEED=2301), fitted once.
