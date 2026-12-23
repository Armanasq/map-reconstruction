# Chapter 12: run records

`labs/ch12/evaluate.py`, records in `evaluate/smoke` (30 sweeps, 100,000 sample points) and `evaluate/full` (683 sweeps, 1,000,000 sample points). The dataset's code was read and called at commit `b456e1e`. The checks were written before the run.

| Check | Demanded | Full run | Result |
|---|---|---|---|
| E0 | the survey read by `recon3d.pcd` and by Open3D gives identical coordinates | identical, 64,603,395 points | pass |
| E1 | `recon3d.metrics` equals the official accuracy, completeness, precision, recall and F-score within 1e-12 at 3, 5, 10 and 20 cm | difference 0.0 | pass |
| G1 | precision at 5 and 10 cm after a shift of 1, 2, 5 and 10 cm predicted within 0.02 from the survey's local planes | off by 0.035 at 10 cm (0.653 measured, 0.618 predicted) | **fail** |

- Cause of G1, tested by `labs/ch12/diag_g1.py` on the smoke map (0.781 measured, 0.753 predicted, gap 0.027): points whose survey neighbourhood is not planar, 34 % of the sample, account for 0.021. Points that find a survey point on another surface, the first guess, account for 0.001. On planar neighbourhoods the prediction is low by 0.009, which is 0.006 of the gap
- The benchmark script `main.py` imports `get_recon_metrics_multi_thresholds` from `eval.py`, which does not define it at that commit. The lab calls `get_distances` and `get_recon_metrics_from_dist` once per threshold
- The octree filter of the benchmark is not reproduced
- Trajectory of another point of the device, `labs/ch12/lever.py`, record `lever/lever.json`: 6,809 poses of the Keble College 04 reference, scored against themselves with the point moved by 7 cm. ATE 6.86, 7.00 and 0.84 cm and RPE over 1 s 14.0, 14.0 and 6.7 mm along x, y and z of the device. The known answers (no offset gives 0; a device turning in place gives 7 cm across the axis, 0 along it, and 12.2 mm of RPE over 10°) hold
- Recall per voxel of the survey (Section 12.5): map of every 20th sweep, first of the 20 maps in `results/ch13/replicates/full/replicates.json`, 5 cm, within 15 m of the path: 0.7149 per survey point, 0.6249 with one vote per occupied 5 cm voxel of the survey
- A second run from a clean clone of commit `f179ac2` gave byte-identical smoke, full and diagnostic files; 56 tests passed. The answers to the exercises were checked by hand

## Engineering page

Expectations printed by the page before the alignment experiment, and what came out:

- aligning the correct map by ICP moves it by less than 1 cm and changes precision by less than 0.005: held (0.58 cm, 0.0044)
- unaligned offset below 0.5, after any alignment within 0.005 of the correct map: held (0.311; 0.824 to 0.829)
- alignment recovers less than half of what the drift cost: held (at most 0.11 of 0.34)
- the similarity fit finds a scale within 0.1 % of 1 for the drifting map: wrong, it found 0.9977. It gains 0.0004 over the rigid fit, within the 0.01 expected

Not tested: what the points alone in their 5 cm voxel lie on, why the similarity fit of this drift prefers a scale below 1, and which of the points a metre or more from the survey are objects and which are errors.
