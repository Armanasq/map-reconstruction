# 15. Accumulating a point-cloud map

The simplest map there is: put every return of the walk in the world frame and keep them all. Nothing is fused, smoothed or estimated, and the poses are the reference's. Everything later in the course is measured against this map, so its faults need to be known, including the ones this chapter cannot yet explain.

## 15.1 From sweeps to the world frame

Chapter 14 settled how: each return gets the pose at its own time, with returns nearer than 1 m and beyond 60 m dropped. The only new question is scale. Keble College 04 has 6,825 sweeps with a pose and 202,706,152 returns after the filters. The lab places them in parallel, sweep by sweep, and sorts them into 25 m squares of ground on disk, as four float32 values per return: position and sweep number. That is 3.2 GB. Each square is then reduced on its own. A voxel grid with one origin for the whole site makes the squares fit together without seams.

## 15.2 Counting a beam twice

In dual-return mode the QT64 reports two echoes for each firing, and when a beam meets one surface both echoes are the same return. Chapter 11 counted them: 95.72 % of two-echo slots carry identical copies.

Keeping both does not move a single point, but it changes every count. A wall hit squarely gets two returns per beam. The edge of a branch, where the beam splits and the echoes differ, gets one return on each surface. Any method that treats return counts as evidence, from a density threshold to the weight of a fused surface, then gives solid surfaces twice the say of edges and foliage for no physical reason. The course removes the second copy of identical pairs before anything else (`recon3d.spires.dual_duplicate_mask`).

The lab counts the identical copies again, over all 6,828 sweeps, with the function the course uses from here on, and compares the count with Chapter 11's, which came from separate code. Both give 189,860,073. That is 47.9 % of all the returns in the recording. With the copies gone, the range limits applied and the three sweeps the trajectory does not cover left out, 202,706,152 returns remain.

## 15.3 Voxels and outliers

A 1 cm voxel filter replaces the returns in each cell with their mean. It makes the map smaller and evens out density: a wall the operator walked past twenty times and a roof seen once both end up with about one point per square centimetre of surface they show. Chapter 12 showed what coarser voxels cost, and the lab uses 1 cm, the official evaluation's choice.

Statistical outlier removal is the usual next step. In Open3D's version, used here, it takes for each point the mean distance to its 20 nearest neighbours, and removes the point if that mean is more than two standard deviations above the average over the cloud. The rule is one-sided: points in unusually dense places are kept. It is meant for isolated noise. What it actually removes on this map is a measurement, not an assumption.

The lab first checks the filter where the answer is known: on a 10 m square plane sampled every centimetre with 2 mm noise, plus 1 % of points scattered 0.3 to 1 m off it, it removes every scattered point and none of the plane's. It then runs the filter on the map, tile by tile with a 1 m margin so that no tile edge looks sparse.

On the map it removes 2.8 % of the points, 4.87 million. A quarter of those lie more than 20 cm from the survey, against 3.0 % of the map as a whole, so the filter does prefer points that are wrong. It still leaves most of them: it removes 1.21 million of the 5.14 million far points. The other three quarters of what it removes are within 20 cm of the survey, real surface sampled thinly enough to look isolated. The two effects show in the scores, each with the paired block bootstrap of Chapter 13:

<!-- generated:scores-table -->
| Map | points | precision at 5 cm | recall at 5 cm | median distance to the survey |
|---|---:|---:|---:|---:|
| accumulated, 1 cm voxels | 172,435,140 | 0.807 | 0.910 | 24.4 mm |
| after outlier removal | 167,568,710 | 0.825 | 0.882 |  |
<!-- /generated:scores-table -->

Precision rises by 0.018 (standard error 0.0012) and recall falls by 0.028 (0.0035). The filter trades one for the other, and the exchange rate depends on its two settings, which nothing in the data fixes. Later chapters start from the unfiltered map and say so whenever they filter.

## 15.4 Ghosts

A walk through a college quad is not a walk through a static scene. People cross the path, doors open, a bicycle is moved. An accumulated map keeps all of it, and every such return counts against precision, since the survey was taken on a different day.

On this map, 5.14 million points, 3.0 %, lie more than 20 cm from the survey. Figure 15.1 shows where. They line the façades of the quads, among points seen often and points seen briefly alike. The points seen briefly also spread thinly over the lawns and along the walked path.

<figure class="plate">
<img src="../assets/ch15/far.webp#only-light" alt="Two maps of Keble College seen from above, with the walked path drawn as a line around two quadrangles. Left, far points seen by more than 10 sweeps: they form thin dark lines along the building façades and one large dense patch at the east end. Right, far points seen by 10 sweeps or fewer: the same façade lines, more of them, plus a faint scatter over the open lawns and along the path itself." loading="lazy">
<img src="../assets/ch15/far-dark.webp#only-dark" alt="Two maps of Keble College seen from above, with the walked path drawn as a line around two quadrangles. Left, far points seen by more than 10 sweeps: they form thin dark lines along the building façades and one large dense patch at the east end. Right, far points seen by 10 sweeps or fewer: the same façade lines, more of them, plus a faint scatter over the open lawns and along the path itself." loading="lazy">
<figcaption><b>Figure 15.1.</b> Map points more than 20 cm from the survey, seen from above and counted in 0.5 m cells, split by how many sweeps put a return in their 10 cm voxel. The orange line is the walked path. Code: <code>labs/ch15/accumulate.py</code>, <code>chart.py</code>.</figcaption>
</figure>

The analysis written before the run joined far points into groups of touching 10 cm voxels and looked at the largest ones in the camera images. On the smoke run's 60 sweeps, the groups were small, and their crops fell on open doors, windows and an archway. On the full map the method does not work. Far points along a façade touch each other along its whole length, so the 20 largest of the 69,992 groups hold half of all far points and are 10 to 24 m across. A crop centred on such a group shows a scene, not a cause: a wall with a climbing plant, an alley with a parked van, a lawn with trees in planters.

<!-- generated:groups-table -->
| Group | far points | extent x × y × z (m) | height from the sensor path (m) | median sweeps | seen over (s) |
|---:|---:|---|---|---:|---:|
| 1 | 218,477 | 22 × 15 × 5 | -1.3 to +3.2 | 8 | 246 |
| 2 | 1,265,075 | 24 × 24 × 16 | -3.8 to +11.8 | 50 | 172 |
| 3 | 166,716 | 16 × 16 × 13 | -2.0 to +11.2 | 6 | 113 |
| 4 | 116,185 | 13 × 10 × 4 | -1.3 to +2.9 | 10 | 681 |
| 5 | 65,965 | 13 × 10 × 4 | -1.5 to +2.8 | 7 | 581 |
| 6 | 72,525 | 27 × 9 × 3 | -1.6 to +1.6 | 11 | 673 |
| 7 | 64,726 | 10 × 10 × 3 | -1.8 to +1.5 | 7 | 165 |
| 8 | 163,738 | 4 × 9 × 13 | -1.9 to +11.0 | 26 | 48 |
| 9 | 36,967 | 9 × 13 × 3 | -1.4 to +1.4 | 5 | 175 |
| 10 | 25,310 | 6 × 3 × 11 | -1.0 to +10.1 | 3 | 39 |
<!-- /generated:groups-table -->

Groups are ranked by the number of 10 cm voxels they occupy. Group 2 alone holds a quarter of all far points, in a block 24 m wide and 16 m tall at the east end of the site, and its points were seen by a median of 50 sweeps. No camera image showed its centre, so what it is remains unchecked. The heights in the table are measured from the median height of the sensor path, not from the ground. The sensor was carried, so the ground lies below zero on this scale.

How many sweeps saw a point says less than it seems to. 40 % of far points were seen by 10 sweeps or fewer, the median is 16, and a person walking past would be seen by few. So would any surface glimpsed once through a gap. Several large groups were seen over more than 500 s, which rules out a passer-by for them but says nothing about the rest.

A second analysis, added after the full run (`labs/ch15/far.py`), asked a narrower question of a random sample of far points: does the survey have a surface between the point and the walked path? The voxel map keeps neither the beam nor the time of a return, so it used the nearest position on the path as the viewpoint. For 38.5 % of the sample the survey was in the way. A check written before it ran (K2) wanted at least four of six such points to land on a window, a door or another opening in the camera image. It failed twice. The cause tests found that the viewpoint was wrong: 95 % of these points have a clear line of sight from some other position on the path, so the test picked out points hidden from the nearest position, not points seen through anything. A mirror image in window glass, reflected back across the façade, landed no nearer the survey than a control did.

The fix was to stop guessing the viewpoint. `labs/ch15/far_returns.py` goes back to the raw returns of every 100th sweep, 2,050,366 returns, where each one has its own time, sensor origin and echo order (Chapter 14's firing grid). It asks the same question along each return's own beam, with the segment test unchanged. 2.6 % of the sampled returns lie more than 20 cm from the survey, and 18 % of those lie behind a surveyed surface along their own beam. With the true viewpoint, K2 passes as written. Of the six sampled returns, one falls outside every camera image. Four of the other five land on openings (a leaded window, a pane, an archway and a window behind a tree), and the fifth on the edge of a buttress. In the smoke run all five crops fell on windows.

A second check, written before this run, came from the way glass splits a pulse. A terrestrial scanner's pulse that meets a window gives an echo on the glass and further echoes from behind it or from what the glass reflects (Yun and Sim, 2018, Sec. 1 and Fig. 1). If the returns behind the façade come through openings, they should mostly be the last echo of a firing whose two echoes differ. They are: 85 % of them, against 4.2 % of all returns, twenty times as often (check E1). The first echo falls on the glass, the frame or the edge, and the last one in a room or a passage the survey never entered. A footprint that straddles a frame or an edge gives the same pattern, two echoes and the last one behind (Chapter 6, mixed pixels), and the crops do not tell the two apart.

Openings and edges therefore account for at most about a fifth of the far returns. The other 82 % lie in front of the survey along their beams. Of those, 15 % are last echoes of split firings, more than three times the overall share, so edges explain some of them too. What the rest are, whether people, moved objects or plants that changed between the walk and the survey, these measurements do not separate. Chapter 17 carves free space along every beam, and a return that later beams pass through is evidence of a transient.

## 15.5 The first full map of Keble College

Scored as Chapter 12 scores any map, the accumulated map has a precision of 0.807 at 5 cm against the whole survey, and a recall of 0.910 against the survey within 15 m of the path. Its median distance to the survey is 24.4 mm. The mean is 56.7 mm, pulled up by the far points of 15.4.

<!-- generated:threshold-table -->
| Threshold | 3 cm | 5 cm | 10 cm | 20 cm |
|---|---:|---:|---:|---:|
| precision | 0.602 | 0.807 | 0.931 | 0.970 |
| recall | 0.856 | 0.910 | 0.934 | 0.945 |
<!-- /generated:threshold-table -->

Map A of Chapter 13 was built the same way from every 20th sweep. Using all of them raises recall from 0.715 to 0.910 and lowers precision from 0.824 to 0.807. Twenty times the data fills in surfaces and also adds more of what the survey does not contain. The lab did not compute a paired standard error for this difference, so it is reported, not tested. Chapter 20 measures error against the number of observations directly.

Removing every far point and nothing else would raise precision to 0.832. That is the most any cleaning of points more than 20 cm off could gain. The rest of the precision lost is in points 5 to 20 cm from the survey, 16.3 % of the map.

## The lab

`labs/ch15/accumulate.py` builds the map from every sweep with a pose, scores it, filters it and gathers its far points. Three checks were written before it ran:

- S1, a known answer: on a synthetic plane with 1 % of points scattered 0.3 to 1 m off it, the outlier filter removes at least 95 % of the scattered points and at most 1 % of the plane's
- D1 reproduces Chapter 11: over all 6,828 sweeps the identical copies number 189,860,073, to within 0.001 %
- A1 is accounting: the returns written to tiles equal the returns read after the filters, and the return counts of the 1 cm voxels add up to them

All three pass. S1 removes 100 % and 0 %, D1 matches exactly, and A1 counts 202,706,152 at each step. The smoke run, on 60 sweeps, passed S1 and A1. D1 is only compared on the full sequence, where Chapter 11's count applies.

`labs/ch15/far.py` is the second analysis of 15.4. Its check K1, a point behind a synthetic wall seen from in front of it, is in `tests/test_ch15.py` and passes. K2 failed twice on the smoke sample, and the full sample was not run. The two cause tests are in `labs/ch15/diag_k2.py`. `labs/ch15/far_returns.py` repeats the question on the raw returns with their own beams. It checks K2 unchanged, E1 (the echo order of 15.4) and E0, an accounting of the returns: single echoes, plus one per identical pair, plus two per split pair, equal the returns kept. All three pass on the smoke run of 5 sweeps and on the full run of 69.

## Run it yourself

```bash
SPIRES_ROOT=<dataset root> python -W error -m labs.ch15.accumulate runs/ch15/accumulate --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch15.accumulate runs/ch15/accumulate
SPIRES_ROOT=<dataset root> python labs/ch15/chart.py runs
SPIRES_ROOT=<dataset root> python -W error -m labs.ch15.far runs --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch15.far_returns runs --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch15.far_returns runs
```

The full run took 25 min on the course's compute server, with 16 processes reading sweeps. Its peak memory was 45 GB. The records of the published run are in `results/ch15/`. Values to compare:

| File and key | Value |
|---|---|
| `accumulate/full/accumulate.json`, `D1.flagged` | 189860073 |
| `accumulate/full/accumulate.json`, `map.points` | 172435140 |
| `accumulate/full/accumulate.json`, `map.precision` | 0.806861 |
| `accumulate/full/accumulate.json`, `SOR.removed` | 4866430 |
| `far_returns/full/far_returns.json`, `counts.behind` | 9759 |
| `far_returns/full/far_returns.json`, `E1.last_split_share_behind` | 0.846706 |

## Exercises

1. The recording holds 396,712,789 returns. What share of them are identical second copies?
   *Answer: $189{,}860{,}073 / 396{,}712{,}789 = 47.9\,\%$*
2. The outlier filter removed 4,866,430 points, 24.9 % of them far. What share of the map's 5,141,588 far points did it remove, and how much more often does it remove a far point than a point chosen at random?
   *Answer: $0.249 \times 4{,}866{,}430 = 1.21$ million, 23.5 % of the far points. Far points are 3.0 % of the map, so the filter removes them $0.249 / 0.030 \approx 8$ times as often as their share*
3. The map has 172,435,140 points and a precision of 0.8069 at 5 cm. What precision would it have if every point more than 20 cm off were removed and nothing else?
   *Answer: $0.8069 \times 172{,}435{,}140 = 139.13$ million points are within 5 cm. Without the 5.14 million far points, $139.13 / 167.29 = 0.832$*
4. Each return goes to disk as four float32 values, the last being its sweep number. Is a float32 sweep number exact for this sequence, and how large are the tiles?
   *Answer: float32 holds every integer up to $2^{24} = 16{,}777{,}216$ exactly, and the sweep numbers go up to 6,827. The tiles take $202{,}706{,}152 \times 16$ bytes = 3.2 GB*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Yun, J.-S. and Sim, J.-Y. (2018). Reflection removal for large-scale 3D point clouds. *IEEE/CVF CVPR*, 4597–4605. [doi:10.1109/CVPR.2018.00483](https://doi.org/10.1109/CVPR.2018.00483). How glass splits a LiDAR pulse into several echoes. [P]
- Rusu, R. B., Marton, Z. C., Blodow, N., Dolha, M. and Beetz, M. (2008). Towards 3D point cloud based object maps for household environments. *Robotics and Autonomous Systems* 56(11), 927–941. [doi:10.1016/j.robot.2008.08.005](https://doi.org/10.1016/j.robot.2008.08.005). Cited by PCL as the origin of statistical outlier removal. The paper itself was not read here, and the lab uses Open3D's one-sided rule (Section 15.3), not a two-sided band. [P]
- Zhou, Q.-Y., Park, J. and Koltun, V. (2018). Open3D: a modern library for 3D data processing. arXiv:1801.09847. [R]
- Tao, Y. et al. (2025). The Oxford Spires Dataset. *International Journal of Robotics Research*. [doi:10.1177/02783649251369905](https://doi.org/10.1177/02783649251369905). [P]

## State of this chapter

| Item | Status |
|---|---|
| 15.1–15.3, 15.5 | written; S1, D1 and A1 pass |
| 15.4 | the pre-written grouping does not isolate causes at full scale. The viewpoint analysis (`far.py`) failed K2 twice. Redone on raw returns with their own beams (`far_returns.py`): K2, E0 and E1 pass, and about a fifth of the far returns lie behind the survey along their own beams, seen through openings or past edges. The other four fifths are not separated |
| Figure | far points from above. The fly-through the outline asks for is not made: it needs a decimated, error-coloured copy of the map that has not been built |
| Exercises | answers checked by hand |
| Re-run from a clean clone of commit `a257fdf` | smoke, full and far-point outputs byte-identical, crops included; 65 tests pass |
| `far_returns.py` re-run from a clean clone of commit `1afab55` | smoke and full outputs byte-identical to the runs the text quotes; 66 tests pass. The camera crops stay with the run records on the compute host |
