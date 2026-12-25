# Chapter 39: run records

`labs/ch39/site.py` on Keble College 02, 03, 04 and 05. `full/` is the first full run, `all_clouds/` the second one (`--all-clouds`), which places every cloud. `smoke_1/` is the first smoke run.

| Check | Demanded | First run | Every cloud, smoke | Every cloud, full |
|---|---|---|---|---|
| K1 | walk 04 moved by 30° about z and (5, −3, 0.5) m is registered back within 2 cm and 0.05° | pass: 0.21 mm, 0.0007° | pass | pass: 0.28 mm, 0.0006° |
| K2 | the tiled map holds exactly the voxels of the in-memory map | pass: 23,789,418 voxels, 39 tiles | pass | pass: 24,378,465 voxels, 40 tiles |
| K3 | the clouds per walk equal the files in its archive | pass: 805, 769, 724, 646 | pass | pass: 805, 769, 724, 646 |
| K3b, added later | every selected cloud is placed | **failed**: 137 of 2,944 lost | pass | pass |

Predictions for both full runs:

| Quantity | Predicted | First run | Second run | |
|---|---|---|---|---|
| pairs after ICP | within 0.5 m and 1° of the reference | up to 17.7 cm | up to 18.2 cm, 0.30° | held |
| cycles | close within 0.2 m and 0.5° | 03-04-05: 21.6 cm | 03-04-05: 22.2 cm | **failed** |
| most memory of the tiled build | below a third of the map per tile | held | 12 % | held |
| recall gained over the best single walk | at least 0.05 | held | 0.110 | held |
| missed survey within 5 m of a frontier cell | at least half | 27.0 % | 26.6 % | **failed** |

How the second run was predicted to change the first:

| Quantity | First run | Predicted | Second run |
|---|---|---|---|
| recall of walk 04 | 0.554 | 0.562 | 0.562 |
| recall of walk 05 | 0.602 | 0.603 to 0.611 | 0.609 |
| recall of walks 02 and 03 | 0.379, 0.365 | within 0.002 | 0.379, 0.365 |
| recall of the merged map | 0.717 | 0.716 to 0.720 | 0.719 |
| merged voxels | 23,789,418 | 1 to 4 % more | 24,378,465, 2.5 % more |
| distance of a pair from its reference | up to 17.7 cm | changes by less than 3 cm | changes by at most 1.0 cm |
| cycle 03-04-05 | 21.6 cm | still above 20 cm | 22.2 cm |
| missed survey within 5 m of a frontier cell | 27.0 % | 24 to 30 % | 26.6 % |

All of these held. The recall of walk 04 with every cloud had been measured before the second run.

- The first smoke run reported cycle closures of 1.7 to 15.4 m while every pair lay within 0.18 m of the reference. The transforms of the cycle had been multiplied in the wrong order
- The global step for 03 > 04 landed 16.6 cm from the reference in the first run and 1.34 m in the second. Why was not tested
- Clouds lost in the first run: 5 of 805 (walk 02), 9 of 769 (03), 66 of 724 (04), 57 of 646 (05). `spires.interp` returned NaN at a stored time that ends an interval longer than 1 s. `keep_exact=True` repairs it
- All runs but `smoke_1/` were repeated from a clean clone (commit `971cc11`), with the same results to the last digits. The records of `full/` and `smoke/` now hold K3b too, which fails there. Walks of other sites were not tried

## What the measures measure

`labs/ch39/placement.py`, records in `placement/`. It registers the walks again, because the runs above did not store their transforms, and keeps them. The criteria were written before its first run. A review had measured recall and frontier on the full map and the cycles on every 10th cloud before, so the failures of K4 and K5 were expected.

| Check | Demanded | Every 10th cloud | Every cloud |
|---|---|---|---|
| R1 | pairs and cycles repeat the record within 0.1 mm, recall at 10 cm within 1e-6, the number of missed points exactly | pass | pass |
| R2 | a turn of 0.3° moves a ring of 40 m radius by the distance calculated by hand; a cycle's displacement over the three paths is the same from every start within 5 mm | pass | pass |
| K4 | every cycle displaces the paths of its walks by at most 0.2 m RMS | **failed**: 27.5 and 29.9 cm | **failed**: 02-04-05 32.9 cm, 03-04-05 35.4 cm |
| K5 | at least half of the survey points without a voxel within 30 cm lie within 5 m of a frontier cell | **failed**: 38 % | **failed**: 25 % |

The first criteria for cycles and frontier, in the table of predictions, stay with their results.

- Uncertainty of the reference transform at the origin, from blocks of 60 s: 10.8, 5.7, 3.6, 10.9, 10.2 and 5.8 cm for 02 > 03, 02 > 04, 02 > 05, 03 > 04, 03 > 05 and 04 > 05. The reference covers 5, 5, 12 and 10 blocks of walks 02 to 05
- Of the 920,609 points missed at 10 cm, 37.8 % have a voxel within 30 cm, and 71.4 % of those lower than 5 m above the start of walk 04
- Figure 39.4 shows the 572,972 points without a voxel within 30 cm. It first showed all points missed at 10 cm

## Precision of the merged map

`labs/ch39/precision.py`, records in `precision/`. Criteria and expectations were written before its first run. The survey is read to evaluate only.

| Check | Every 10th cloud | Every cloud |
|---|---|---|
| V1: a wall has precision 1, with a second copy 15 cm beside it 0.5; the recall is 1 in both cases | pass | pass |
| V2: voxels of the merged map and points of the survey as in the earlier records, exactly | pass | pass |
| V3: 300 distances equal those found by comparing with every survey point | pass | pass |

| Expected at 10 cm | Every 10th cloud | Every cloud |
|---|---|---|
| merged less precise than its walks on average | held | held, 0.647 against 0.702 |
| merged less precise than walk 05, by less than 0.05 | **failed**, -0.059 ± 0.009 | **failed**, -0.104 ± 0.010 |
| each walk placed by its reference: more precise by 0 to 0.05 | held | **failed**, +0.053 ± 0.011 |

The runs of `placement/` and `precision/`, small and full, were repeated from a clean clone on 24 Dec. Same results.
