# 17. Occupancy and free space

A return says two things. Something reflected the pulse at the end point, and nothing reflected it before. Chapters 15 and 16 used only the first. This chapter uses the second, the space each beam crossed, to take out of the map what a later beam saw through: a person who walked on, a door that was opened. The question is whether the map then agrees with the survey more often, and what it loses.

## 17.1 Occupancy grids and the log-odds update

An occupancy grid divides space into cells, each either occupied or free, and keeps for each cell the probability that it is occupied given every measurement so far. With a static world and cells treated as independent, Bayes' rule for one cell becomes a sum when the probability is written as log-odds, $L = \log\frac{P}{1-P}$:

$$L(n \mid z_{1:t}) = L(n \mid z_{1:t-1}) + L(n \mid z_t)$$

This is Eq. 2 of Hornung et al. (2013). The term $L(n \mid z_t)$ is the inverse sensor model: how much one measurement says about one cell. For a laser, OctoMap uses two values (Sect. 5.1, Eq. 7). A cell in which a beam ended gets $l_\text{occ} = 0.85$, a probability of 0.7. A cell the beam crossed gets $l_\text{free} = -0.4$, a probability of 0.4. A cell no beam reached stays at 0.5, unknown.

The sum has no bound. A wall seen in a thousand sweeps would need more than two thousand beams through it before it read free, which in a static world is right. The world is not static, so OctoMap clamps the sum (Eq. 4, after Yguel et al., 2007):

$$L(n \mid z_{1:t}) = \max\big(\min\big(L(n \mid z_{1:t-1}) + L(n \mid z_t),\, l_\max\big),\, l_\min\big)$$

The library sets the bounds as probabilities, 0.1192 and 0.971. In log-odds they are −2.000 and 3.511, which the paper rounds to −2 and 3.5. The clamp makes the map forget at a fixed rate. A cell at the upper bound turns free after nine beams through it ($3.511/0.405 = 8.7$), however long it was seen before. A cell at the lower bound turns occupied after three hits. This is what lets a map carve out a person who stood in the same place for a minute, and it is also what lets nine unlucky beams take out a piece of wall.

## 17.2 Inverse and forward sensor models

The inverse model decides each cell's update from the beam alone, without looking at the cell's neighbours. Thrun (2003, Sect. 2) calls this "the crucial independence assumption" and shows what it costs, even for a sensor without noise. In his Fig. 2, two beams of one measurement are each turned into a map of their own, and the two maps disagree where they overlap. The combined map keeps the conflict, although another map explains both beams exactly. The problem, he writes, "is common to any occupancy mapping algorithm that updates grid cells independently".

A forward model goes the other way. It predicts what a beam would measure from a given map and pose, and mapping becomes the search for the map under which the measurements are most likely. Thrun searches for that map with expectation maximisation, over all cells at once. The forward model costs far more, since every cell's state affects every beam through it, and Part F builds on it. This chapter's lab uses the inverse model, because it is the one OctoMap uses and the one the dynamic-object methods of 17.5 start from.

## 17.3 Octree occupancy maps

The survey's bounding box, which holds every point of the map, measures 274 by 259 by 79 m. A 10 cm grid over it has 5.6 billion cells, and the full run's map points fall in 5.9 million of them. OctoMap stores the grid in an octree: a cell is split into eight only where a measurement needs it, and eight children with the same value are merged back into their parent. The clamp makes merging common. Once all eight children of a block of free space reach the lower bound, they hold the same value and can be stored once (Hornung et al., 2013, Sect. 3.4).

The lab does not build an octree. It asks one question of the grid: does the cell holding each map point end occupied. Only cells that hold an end point can answer it, and a free update anywhere else cannot change them. The lab therefore keeps the log-odds of those cells alone, in a sorted array, and drops every free update that falls outside it. For the cells it keeps, the result is the same as a full grid, and the full run needs 5.9 million values instead of 5.6 billion.

## 17.4 Free space as evidence on Keble College 04

The lab casts every return of the walk through a 10 cm grid with OctoMap's model and defaults, and keeps a point of Chapter 16's 5 cm voxel map only if its 10 cm cell ends occupied. Before it ran, the expected gain was small. Chapter 15 found that 3 % of its map lies more than 20 cm from the survey, and removing all of those points would raise precision by about 0.025. A fifth of them lie behind the survey, seen through windows and past edges, where no later beam passes, so carving could reach about 0.020 at most. The answerability check put the smallest detectable change at 0.0034 in precision, 0.010 in recall and about 0.024 in the recall of thin structure.

The smoke run, on 60 sweeps, went the other way. Carving removed 18.7 % of the points and lowered precision by 0.0125 (se 0.0061) and recall by 0.019 (se 0.005). Of the 132,466 points it removed, 115,064 lay within 5 cm of the survey. The suspicion, written down before the test, was the angle of incidence. A surface seen at a grazing angle is crossed by the beams of the next sweep on their way to points just beyond it, and Hornung et al. (2013, Fig. 10) show the same thing for a rotating scanner. `labs/ch17/diag_incidence.py` measured each point's angle between its normal and the direction to its sensor. Carving removed 6 % of the points seen within 45° of the normal and 51 % of those seen beyond 75°. The good points it removed had a median angle of 76°, and the good points it kept 41°. Both predictions held. This is the "incidence angle ambiguity" that led Lim et al. (2021) away from ray casting, and the ground problem Zhang et al. (2023) found in OctoMap.

On the full walk, carving removes 47 % of the points and raises precision by 0.102.

<figure class="plate">
<img src="../assets/ch17/carve.webp#only-light" alt="Two panels. Left, bars of the share of points carving removes on the smoke sweeps by angle of incidence: 0.06 below 45 degrees, 0.11 from 45 to 60, 0.26 from 60 to 75 and 0.51 above 75. Right, a dot plot of differences from the control with 95 % intervals for three filters that each remove 11.2 million points. Removing the voxels with the fewest returns raises precision by about 0.20, carving by about 0.10 and random removal by nothing. All three lower recall, carving the most at about 0.14. Thin structure loses 0.32 of recall with carving, 0.25 with the return-count filter and 0.10 at random." loading="lazy">
<img src="../assets/ch17/carve-dark.webp#only-dark" alt="Two panels. Left, bars of the share of points carving removes on the smoke sweeps by angle of incidence: 0.06 below 45 degrees, 0.11 from 45 to 60, 0.26 from 60 to 75 and 0.51 above 75. Right, a dot plot of differences from the control with 95 % intervals for three filters that each remove 11.2 million points. Removing the voxels with the fewest returns raises precision by about 0.20, carving by about 0.10 and random removal by nothing. All three lower recall, carving the most at about 0.14. Thin structure loses 0.32 of recall with carving, 0.25 with the return-count filter and 0.10 at random." loading="lazy">
<figcaption><b>Figure 17.1.</b> Left, the share of the control's points that carving removes on the 60 smoke sweeps, by the angle between the surface normal and the beam. Right, on the whole walk, precision, recall and the recall of each survey class of Chapter 5 for three filters that remove the same 11,188,056 points, each minus the control, with 95 % intervals from the paired block bootstrap. Code: <code>labs/ch17/carve.py</code>, <code>diag_incidence.py</code>, <code>diag_baseline.py</code>, <code>chart.py</code>.</figcaption>
</figure>

<!-- generated:carve-table -->
| Map | points | precision at 5 cm | recall at 5 cm | precision − control (se) | recall − control (se) |
|---|---:|---:|---:|---:|---:|
| 5 cm voxels (control) | 23,715,980 | 0.5531 | 0.9045 | | |
| carved | 12,527,924 | 0.6549 | 0.7670 | +0.1019 (0.0081) | -0.1376 (0.0088) |
| fewest returns removed | 12,527,924 | 0.7512 | 0.8415 | +0.1982 (0.0056) | -0.0630 (0.0058) |
| removed at random | 12,527,924 | 0.5532 | 0.8484 | +0.0001 (0.0001) | -0.0561 (0.0018) |
| carved − fewest returns | | | | -0.0963 (0.0116) | -0.0746 (0.0106) |

| Survey class | survey points | recall of the control | carved − control (se) | fewest returns − control (se) | random − control (se) |
|---|---:|---:|---:|---:|---:|
| thin | 14,057 | 0.5838 | -0.3204 (0.0412) | -0.2518 (0.0206) | -0.1034 (0.0068) |
| vegetated | 406,774 | 0.8281 | -0.1947 (0.0175) | -0.1487 (0.0087) | -0.0963 (0.0019) |
| planar | 5,462,269 | 0.8706 | -0.1457 (0.0117) | -0.0606 (0.0073) | -0.0503 (0.0022) |
| edge | 7,106,359 | 0.8646 | -0.1620 (0.0113) | -0.1090 (0.0092) | -0.0735 (0.0025) |
<!-- /generated:carve-table -->

The full result is five times the estimate, and the estimate was made for the wrong map. It counted Chapter 15's 1 cm map, whose precision is 0.807. The lab carves Chapter 16's 5 cm voxels, whose precision is 0.553 because a third of them hold a single return and most of those are off the survey (Chapter 16, "The control"). Carving removed 56 % of the single-return voxels and 43 % of the others. That raised a question the lab had not asked: is the gain the work of free space, or of removing thinly seen voxels, which a filter that casts no ray can also do?

`labs/ch17/diag_baseline.py` tests it with two more filters, each removing as many points as carving. One removes the points whose voxels hold the fewest returns, ties broken at random. It ends up removing every voxel with one or two returns and some with three. The other removes points at random. The prediction, written before the run, was that the return-count filter gains at least 0.08 in precision, four fifths of carving's gain. It gained 0.198. Against carving, paired, it is 0.096 higher in precision (se 0.012) and 0.075 higher in recall (se 0.011). Random removal leaves precision unchanged, +0.0001 with a standard error of 0.0001, as it should, and costs 0.056 of recall. That is the price of removing 47 % of the points anywhere. Carving pays 0.138.

Carving does remove what it was built to remove. 59 % of the control's points that are more than 5 cm from the survey are gone after carving, and K3 shows that a cluster seen once in front of a wall disappears whole. It also removes 4.9 million points that are within 5 cm of the survey, 44 % of everything it removes. The return-count filter removes 71 % of the points off the survey and keeps more of the good ones. The two filters agree on 54 % of the points they remove.

Thin structure pays most, as 17.1 expected: a thin object is hit by few beams and crossed by many that pass beside it at 10 cm resolution. Carving lowers its recall from 0.584 to 0.263, a loss of 0.32 (se 0.041), against 0.25 for the return-count filter and 0.10 for random removal. Vegetation loses 0.19, planar surfaces 0.15 and edges 0.16.

On this walk, with OctoMap's default model at 10 cm, free space is worse evidence than the number of returns a voxel collects. That verdict covers one setting. The lab did not change the sensor model, the resolution or the clamps, and it did not test the remedies of 17.5: keeping the ground out of the ray casting (Zhang et al., 2023), counting a stretch beyond each end point as occupied (Duberg et al., 2024), or stopping each ray at the first voxel its own scan filled (Schauer and Nüchter, 2018). OctoMap was built to map space for a robot to move through, where a hole in a wall seen at a grazing angle costs little. As a filter for a survey-grade map it removes too much.

## 17.5 Dedicated dynamic-object removal methods, and their assumptions

Methods built for removing dynamic objects from point-cloud maps keep the idea of free space and change what counts as evidence.

The peopleremover of Schauer and Nüchter (2018) marks a voxel "see-through" if a line of sight from another scan crosses it, and removes every point in a see-through voxel. A single crossing is enough. To keep a scan from erasing its own surface, a ray stops at the first voxel that holds a point of the same scan. Their Fig. 3 shows the two failures this does not prevent: a surface scanned at a shallow angle, crossed by a later beam to a neighbouring point, and the tip of a thin structure that only one scan measured. They also replace OctoMap's voxel traversal with one that does not accumulate floating-point error and handles rays that start on a voxel face, since the open-source traversals they tested "result in false positives as well as false negatives in certain situations".

DUFOMap (Duberg et al., 2024) keeps one flag per voxel: has it ever been observed empty. A point in such a "void" voxel is dynamic. It does not count evidence at all, so it has no clamp to tune. Pose error and range noise are handled near the end point instead: voxels within a distance set by the localization error of a hit cannot become void, and a stretch of the ray beyond each end point counts as a hit. It still needs a beam to pass through the space: in their words the method "must see at least the region as void once", so a slow bus whose space is never seen empty stays in the map.

ERASOR (Lim et al., 2021) does not trace beams. It divides the space around each scan into the bins of a polar grid and describes each bin by the height spread of its points, highest minus lowest (their Eq. 6). Where the spread differs between the scan and the map, it fits a ground plane in the bin and keeps the ground. Its assumption is that dynamic objects stand on the ground. The authors chose this because visibility methods suffer from what they call incidence angle ambiguity (their Sect. II, Fig. 2a): far along a flat ground, a beam to one ground point passes just above its neighbours, and they can be "falsely considered as dynamic objects".

Zhang et al. (2023) compared these methods on the same maps and found the same problem in OctoMap, the "sparse LiDAR ground problem", with ground points removed in rings. Their improved OctoMap removes outliers first, estimates the ground, and keeps the estimated ground out of the ray casting, which they report stops ground points being removed.

## The lab

`labs/ch17/carve.py` rebuilds Chapter 16's 5 cm voxel map as the control, casts every one of its 202,706,152 returns through a 10 cm grid in time order, and keeps a control point if its 10 cm cell ends occupied. Each ray starts at the sensor's position at the return's own time, as in Chapter 14. The traversal follows OctoMap's `computeRayKeys`, which walks the grid as Amanatides and Woo (1987) do: the origin's cell and every cell entered before the end point's cell are free, and the end point's cell is not. Within one sweep a cell is updated once, and a cell that holds an end point of the sweep is updated as occupied only, as OctoMap's `computeUpdate` does. The model values are the library defaults of 17.1. The checks, written before the first scored run:

- K1, known answers worked by hand: a ray along x from (0.05, 0.05, 0.05) to (0.35, 0.05, 0.05) crosses cells 0, 1 and 2 and ends in 3. A ray to (0.25, 0.27, 0.05) crosses (0,0), (0,1), (1,1) and (1,2), and a ray inside one cell crosses none. On 2,000 random rays, the cells crossed are exactly those the segment passes through, and their number is the sum of the key differences along the three axes
- K2, the clamp worked by hand: one hit then ten misses gives −2.000, five hits give 3.511, three misses after that give 2.295
- K3, a known answer on synthetic data: Chapter 16's room, moved off the cell faces by a few centimetres and seen whole from three positions, with a cluster of 300 points 0.5 m in front of a wall that only the first sweep sees. Carving removes at least 95 % of the cluster and keeps at least 99 % of the wall
- A1, accounting: rays cast, returns read and returns in the control all equal 202,706,152
- A2, accounting: every control point's 10 cm cell is one the lab tracks
- R1, reproduction: the control scores Chapter 16's 0.81423 and 0.14499 on the smoke run, 0.55308 and 0.90450 on the full run

K1 and K2 first failed in the unit tests, before any real data, on expected values written by hand. The diagonal ray crosses y = 0.1 at 22.7 % of its length, before it crosses x = 0.1 at 25 %, so its second cell is (0,1), not (1,0). The upper clamp is 3.511, not the paper's 3.5. The expected values were corrected and the code was left as it was. K1 then failed on 15 of the 2,000 random rays, each with one cell more than the reference, which sampled the segment every 0.05 mm. An exact test of where the segment enters and leaves each cell showed that it runs 6 to 47 µm inside each of those cells, between two samples. The reference had missed them, so it was replaced by the exact test, and the criterion was kept.

The first smoke run failed A2: 8 of 706,823 control points had a 10 cm cell the lab did not track. All 8 lie within 1.5 µm of a cell face. The control stores positions as 32-bit floats, whose rounding reaches 3.8 µm at these coordinates, and the lab keyed the end points with 64-bit floats, so a point could fall on one side of a face in the control and on the other in the grid. With the end points rounded to 32 bits as the map stores them, no point is missing.

The full run failed R1. Its recall is 0.9045213, which is 2.1 × 10⁻⁵ from 0.90450 with a tolerance of 10⁻⁵. The reference had been typed from a table rounded to four digits and padded with a zero. Chapter 16's record holds 0.9045213339157371 and 0.5530766597037103, and the control equals both in every digit. R1 stays failed. A new check, R1b, compares with the values in the records to 10⁻¹², and passes on the smoke run.

All other checks pass on both runs. K3 removed all 300 cluster points and kept every wall point.


## Run it yourself

```bash
SPIRES_ROOT=<dataset root> python -W error -m labs.ch17.carve runs/ch17/carve runs/ch01 runs/ch05/classify/full --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch17.carve runs/ch17/carve runs/ch01 runs/ch05/classify/full
SPIRES_ROOT=<dataset root> python -W error -m labs.ch17.diag_incidence runs/ch17/diag/diag_incidence.json
SPIRES_ROOT=<dataset root> python -W error -m labs.ch17.diag_baseline runs/ch17/baseline runs/ch01 runs/ch05/classify/full
python labs/ch17/chart.py runs
```

The lab needs Chapter 1's 4 cm survey and Chapter 5's labels for the class recall. The full run casts 202,706,152 rays through 26.9 billion cell crossings in 76 minutes with eight processes, and took an hour and a half in all. It ran inside a 16 GB memory limit. The tracked cells and their log-odds take 70 MB, and the rest is the voxel map and the scoring. `diag_baseline.py` repeats the carving and scores four maps, which took 78 minutes. The records of the published run are in `results/ch17/`. Values to compare:

| File and key | Value |
|---|---|
| `carve/full/carve.json`, `voxels.tracked` | 5935011 |
| `carve/full/carve.json`, `A1.crossings` | 26906158665 |
| `carve/full/carve.json`, `removed.points` | 11188056 |
| `carve/full/carve.json`, `scores.carved.precision` | 0.654932 |
| `baseline/full/baseline.json`, `scores.count.precision` | 0.751241 |
| `diag/diag_incidence.json`, `removal_share_75_90` | 0.511396 |

## Exercises

1. The control holds 23,715,980 points at a precision of 0.5531, and the carved map 12,527,924 at 0.6549. What share of the points carving removed lay within 5 cm of the survey?
   *Answer: $(0.5531 \times 23.716 - 0.6549 \times 12.528)/11.188 = 0.439$*
2. A wall cell sits at the upper clamp, 3.511. How many beams through it make it free with OctoMap's $l_\text{free} = -0.405$, and with half of that?
   *Answer: $3.511/0.405 = 8.7$, so 9 beams, and $3.511/0.203 = 17.3$, so 18*
3. The paired standard error of carving minus the return-count filter is 0.0116 in precision. What is the smallest difference this comparison detects with 80 % power at the 5 % level, and is the measured −0.096 one?
   *Answer: $2.8 \times 0.0116 = 0.032$, so yes, three times over*
4. Random removal of 47 % of the points cost 0.056 of recall, carving 0.138. Using the incidence result of 17.4, where on a walk through a college would you expect the extra loss to sit?
   *Expected answer, not measured: on surfaces seen at grazing angles, the ground ahead of and behind the walker, façades seen along their length, roofs and the tops of walls*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Hornung, A., Wurm, K. M., Bennewitz, M., Stachniss, C. and Burgard, W. (2013). OctoMap: an efficient probabilistic 3D mapping framework based on octrees. *Autonomous Robots* 34(3), 189–206. [doi:10.1007/s10514-012-9321-0](https://doi.org/10.1007/s10514-012-9321-0). The log-odds update (Eq. 2), the clamping (Eq. 4), the sensor model (Eq. 7) and the library's ray traversal and per-scan update, without the octree. [I]
- Amanatides, J. and Woo, A. (1987). A fast voxel traversal algorithm for ray tracing. *Proceedings of Eurographics*, Amsterdam. Cited as OctoMap cites it, and followed through OctoMap's code. [P]
- Yguel, M., Aycard, O. and Laugier, C. (2007). Update policy of dense maps: efficient algorithms and sparse representation. In *Field and Service Robotics*, Springer Tracts in Advanced Robotics 42, 23–33. Read through Hornung et al. (2013). [P]
- Thrun, S. (2003). Learning occupancy grid maps with forward sensor models. *Autonomous Robots* 15(2), 111–127. [doi:10.1023/A:1025584807625](https://doi.org/10.1023/A:1025584807625). [P]
- Schauer, J. and Nüchter, A. (2018). The peopleremover: removing dynamic objects from 3-D point cloud data by traversing a voxel occupancy grid. *IEEE Robotics and Automation Letters* 3(3), 1679–1686. [doi:10.1109/LRA.2018.2801797](https://doi.org/10.1109/LRA.2018.2801797). [P]
- Lim, H., Hwang, S. and Myung, H. (2021). ERASOR: egocentric ratio of pseudo occupancy-based dynamic object removal for static 3D point cloud map building. *IEEE Robotics and Automation Letters* 6(2), 2272–2279. [doi:10.1109/LRA.2021.3061363](https://doi.org/10.1109/LRA.2021.3061363). [P]
- Zhang, Q., Duberg, D., Geng, R., Jia, M., Wang, L. and Jensfelt, P. (2023). A dynamic points removal benchmark in point cloud maps. *IEEE International Conference on Intelligent Transportation Systems (ITSC)*, 608–614. [doi:10.1109/ITSC57777.2023.10422094](https://doi.org/10.1109/ITSC57777.2023.10422094). [P]
- Duberg, D., Zhang, Q., Jia, M. and Jensfelt, P. (2024). DUFOMap: efficient dynamic awareness mapping. *IEEE Robotics and Automation Letters* 9(6), 5038–5045. [doi:10.1109/LRA.2024.3387658](https://doi.org/10.1109/LRA.2024.3387658). [P]

## State of this chapter

| Item | Status |
|---|---|
| 17.1–17.3, 17.5 | written. The octree itself is described, not built |
| 17.4 | scored on the full walk. Carving raises precision by 0.102 and lowers recall by 0.138. A return-count filter that removes as many points does better on both, by 0.096 and 0.075. The smoke run's precision loss was explained by test (incidence angle). The pre-run headroom of 0.020 was computed for the wrong map |
| Lab | K1, K2, K3, A1, A2 and R1b pass. R1 failed on the full run: its reference was typed from a rounded table, and the control equals Chapter 16's record in every digit. R1 stays failed |
| Diagnostics | `diag_incidence.py`, both predictions held. `diag_baseline.py`, B1–B3 pass and the prediction held |
| Figure | Figure 17.1, light and dark |
| Exercises | answers 1–3 checked by hand, 4 marked as expected |
| Re-run from a clean clone of commit `cf8793a` | smoke and full scores identical in every digit to the first run, and the incidence diagnostic and the baseline scores byte-identical. Only the timings differ. K1, K2, K3, A1, A2, R1b, B1, B2 and B3 pass, and R1 fails on the full run as before. 71 tests pass |
