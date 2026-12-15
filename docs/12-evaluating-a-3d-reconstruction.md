# 12. Evaluating a 3D reconstruction

Part C comes before any reconstruction method, on purpose. A method can only be improved against a measurement, and a measurement that cannot see an improvement will hide it. This chapter takes the dataset's own evaluation apart and checks two things: that it computes what it says, and that it reacts to a known error the way geometry says it must.

## 12.1 Distances between point sets

Every metric here is built from one operation: for each point of one set, the distance to the nearest point of the other. With $\mathcal M$ the reconstruction and $\mathcal G$ the reference,

$$d(\mathbf m, \mathcal G) = \min_{\mathbf g \in \mathcal G} \lVert \mathbf m - \mathbf g \rVert .$$

It is not symmetric. $d(\mathbf m, \mathcal G)$ asks whether the map's points lie on the reference; $d(\mathbf g, \mathcal M)$ asks whether the reference is covered by the map. A map with one perfect point has perfect distances one way and terrible ones the other.

The distance is to the nearest *point*, not the nearest surface. A reference sampled every centimetre puts a floor under it: a map point exactly on the surface, halfway between two reference points, is still about 0.5 cm from both. Section 12.5 comes back to this.

## 12.2 The metrics

From the two sets of distances, the dataset's evaluation (`oxspires_tools/eval.py`) reports:

| Metric | definition | asks |
|---|---|---|
| accuracy | mean of $d(\mathbf m, \mathcal G)$ over the map | how far the map's points are from the truth, on average |
| completeness | mean of $d(\mathbf g, \mathcal M)$ over the reference | how far the truth is from the map |
| precision at $\tau$ | share of map points with $d < \tau$ | how much of the map is right |
| recall at $\tau$ | share of reference points with $d < \tau$ | how much of the truth the map found |
| F-score at $\tau$ | $2PR/(P + R)$ | both, in one number |

The Chamfer distance is the average of accuracy and completeness, and the Hausdorff distance the largest distance either way. Neither is in the dataset's code; the course's `recon3d/metrics.py` adds them. Means are dominated by the worst points, which is why the thresholded shares are usually preferred: one stray point 50 m away moves the mean and not the precision.

The dataset's benchmark uses four thresholds, 3, 5, 10 and 20 cm. The paper's Table 4 reports 5 and 10 cm.

## 12.3 Preparing the reference

The official pipeline (`scripts/reconstruction_benchmark/main.py`, commit `b456e1e`) does three things to the map before scoring:

1. crops it to the axis-aligned box of the survey
2. downsamples it to 1 cm voxels with Open3D
3. removes map points that fall in space the survey never observed, using an OctoMap of 10 cm cells built by casting rays from each survey scan's position

The third step needs the individual survey scans, which are not among the files on this course's server. It also needs a compiled extension. The lab does steps 1 and 2 with the same Open3D calls and skips step 3, so its precision can only be lower than the official one: points in unobserved space count against it here.

There is a second problem with reproducing the benchmark exactly. At that commit, `main.py` imports a function `get_recon_metrics_multi_thresholds` from `eval.py`, and `eval.py` does not define it. The benchmark as published fails on import. The lab calls the two functions `eval.py` does define, once per threshold, which is evidently what was intended.

The reference is never cropped to what the map could have seen. Every survey point counts in recall, including the far side of buildings that one walk never passed.

## 12.4 Recall on what was observed

<!-- generated:region-table -->
| Reference | survey points | recall at 5 cm | at 10 cm | at 20 cm |
|---|---:|---:|---:|---:|
| whole survey | 64,603,395 | 0.725 | 0.844 | 0.880 |
| map's box | 64,510,773 | 0.726 | 0.846 | 0.881 |
| within 15 m of the path | 56,805,957 | 0.805 | 0.910 | 0.936 |
<!-- /generated:region-table -->

The survey covers more than one walk can see. Its scanner stood in places the walk never passed, and it saw roofs and the far sides of walls. The lab scores the same map against three versions of the reference: the whole survey, the survey inside the map's bounding box, and the survey points within 15 m of the walked path.

Cropping to the map's box removes 92,622 points and changes nothing. The 15 m corridor removes 7.8 million, 12 % of the survey, and recall at 5 cm rises from 0.725 to 0.805. That 0.08 is not a property of any method. It is the share of the survey this walk had no line of sight to, and no reconstruction from Keble College 04 can recover it.

Later chapters report recall within 15 m of the path, and say so. The official definition, against the whole survey, stays in the comparison table, since that is the number other papers print.

## 12.5 Sampling, and how it moves precision

<!-- generated:sampling-table -->
| Map voxel | points | accuracy | precision at 5 cm | recall at 5 cm, within 15 m of the path |
|---:|---:|---:|---:|---:|
| 1 cm | 19,939,788 | 5.31 cm | 0.823 | 0.805 |
| 2 cm | 17,960,458 | 5.57 cm | 0.811 | 0.804 |
| 5 cm | 9,022,072 | 7.56 cm | 0.733 | 0.792 |
| 10 cm | 3,234,613 | 12.00 cm | 0.634 | 0.584 |
<!-- /generated:sampling-table -->

The official pipeline downsamples the map to 1 cm voxels before scoring. Open3D's voxel filter replaces the points of each voxel with their mean. A coarser voxel thins the map and also moves its points: the mean of a voxel that holds a corner, two surfaces or a branch lies on none of them.

From 1 to 2 cm, precision at 5 cm drops by 0.012. At 5 cm voxels it is 0.089 lower, and at 10 cm 0.189. Recall holds until the voxels reach 5 cm and then falls to 0.584. With 10 cm voxels on a flat wall, a survey point can sit up to 7 cm from the nearest map point, half the voxel's diagonal, so many fail a 5 cm threshold on spacing alone.

Two consequences follow. A method that outputs a sparse map pays in recall for being sparse, not for being wrong. And two methods must be compared at the same voxel size, or the comparison measures the filter.

## 12.6 Results by structure class

Chapter 5 labelled the survey's points as planar, edge, thin and vegetated. Scoring each class separately is the natural next step, since a method that smooths will lose edges and thin structure while its planar score improves. This chapter does not do it yet: Chapter 5's labels are provisional, and the next chapter's statistics are needed before a per-class difference can be called real.

## 12.7 Trajectory metrics

Chapter 10 reproduced the dataset's trajectory table, all 32 values. Three ideas from it belong here:

- **Absolute trajectory error** (ATE): the RMS of position differences after the best rigid alignment of the whole trajectory. It measures global consistency. A single wrong turn early on costs every later pose
- **Relative pose error** (RPE): the error of the motion over a fixed interval, say 1 s or 10 m, averaged over the trajectory. It measures drift and is blind to where the drift started
- **SE(3) or Sim(3)**: whether the alignment may also scale. A camera-only method recovers scale only up to a factor, and with Sim(3) its error says how good the shape is; with SE(3) it also charges the scale. On Blenheim Palace 05, COLMAP's trajectory is 0.26 m off under SE(3) and 0.038 m under Sim(3) (Chapter 10)

## 12.8 Why trajectory and map errors are measured apart

A map built from poses inherits their errors, but not one for one. A translation error of the poses moves the whole map; precision then falls by an amount that depends on the scene's geometry, as the lab shows below. A small rotation error moves near points little and far points a lot. And a map can be poor with perfect poses: noise, motion blur of the scan, wrong fusion. A good ATE does not certify a map, and a good map score does not certify the trajectory. This course measures both, separately.

## The lab

`labs/ch12/evaluate.py` builds a map from every tenth sweep of Keble College 04, de-skewed with the reference trajectory, and evaluates it against the Keble College survey. Three checks were written before it ran:

- **E0**: the survey read by the course's PCD reader and by Open3D gives identical coordinates
- **E1**: the course's metrics give the official values at every threshold, to within $10^{-12}$
- **G1**: shifting the map by a known amount changes precision as predicted from the unshifted geometry

The map holds 20,283,629 returns from 683 sweeps, 19,939,788 points after the 1 cm voxel filter. The survey has 64,603,395 points.

E0 passes: both readers return the same 64,603,395 coordinates, bit for bit. E1 passes with a largest difference of exactly zero: the course's metrics and the official functions give the same accuracy, completeness, precision, recall and F-score at all four thresholds. This is the map's official score, without the octree filter of Section 12.3:

<!-- generated:official-table -->
| Threshold | precision | recall | F-score |
|---:|---:|---:|---:|
| 3 cm | 0.6223 | 0.5136 | 0.5628 |
| 5 cm | 0.8228 | 0.7253 | 0.7710 |
| 10 cm | 0.9376 | 0.8443 | 0.8885 |
| 20 cm | 0.9727 | 0.8797 | 0.9239 |
<!-- /generated:official-table -->

### A known error

Shift the whole map by a known amount, and the score should change by a predictable amount. The prediction uses only the unshifted map and the survey. For each map point, take its nearest survey point $\mathbf q$ and the normal $\mathbf n$ of the survey around $\mathbf q$, from the 20 nearest survey points. Split the offset $\mathbf p - \mathbf q$ into a part along the normal, $s$, and a part along the surface, $g$. If the surface is a plane, a shift $d$ along $x$ changes the distance to

$$\sqrt{(s + d\,n_x)^2 + g^2} .$$

A point on a wall facing $x$ moves straight off it; a point on a wall facing $y$ slides along it and keeps its distance. The prediction was computed for a million map points and compared with the measured precision at each shift.

Up to 2 cm, prediction and measurement agree within 0.0013. At 5 cm the gap is 0.012, at 10 cm 0.035, and G1, which allowed 0.02, **fails**. The measured precision is always the higher one.

<figure class="plate">
<!-- generated:fig12-1-chart -->
<svg class="chart" viewBox="0 0 640 300" role="img" aria-labelledby="f121t f121d">
<title id="f121t">Precision of the map against a shift along x, measured and predicted</title>
<desc id="f121d">At a 0 cm shift, precision at 5 cm is 0.823 measured and 0.823 predicted; at 10 cm, 0.938 and 0.938. At a 1 cm shift, precision at 5 cm is 0.823 measured and 0.822 predicted; at 10 cm, 0.938 and 0.938. At a 2 cm shift, precision at 5 cm is 0.817 measured and 0.816 predicted; at 10 cm, 0.938 and 0.937. At a 5 cm shift, precision at 5 cm is 0.772 measured and 0.760 predicted; at 10 cm, 0.931 and 0.930. At a 10 cm shift, precision at 5 cm is 0.653 measured and 0.618 predicted; at 10 cm, 0.884 and 0.870. At a 20 cm shift, precision at 5 cm is 0.511 measured and 0.463 predicted; at 10 cm, 0.735 and 0.695.</desc>
<line class="grid" x1="56" x2="490" y1="256.0" y2="256.0"/><text class="tick" x="50" y="260.0" text-anchor="end">0.0</text>
<line class="grid" x1="56" x2="490" y1="208.4" y2="208.4"/><text class="tick" x="50" y="212.4" text-anchor="end">0.2</text>
<line class="grid" x1="56" x2="490" y1="160.8" y2="160.8"/><text class="tick" x="50" y="164.8" text-anchor="end">0.4</text>
<line class="grid" x1="56" x2="490" y1="113.2" y2="113.2"/><text class="tick" x="50" y="117.2" text-anchor="end">0.6</text>
<line class="grid" x1="56" x2="490" y1="65.6" y2="65.6"/><text class="tick" x="50" y="69.6" text-anchor="end">0.8</text>
<line class="grid" x1="56" x2="490" y1="18.0" y2="18.0"/><text class="tick" x="50" y="22.0" text-anchor="end">1.0</text>
<text class="tick" x="56.0" y="272" text-anchor="middle">0 cm</text>
<text class="tick" x="164.5" y="272" text-anchor="middle">5 cm</text>
<text class="tick" x="273.0" y="272" text-anchor="middle">10 cm</text>
<text class="tick" x="381.5" y="272" text-anchor="middle">15 cm</text>
<text class="tick" x="490.0" y="272" text-anchor="middle">20 cm</text>
<text class="tick" x="273.0" y="294" text-anchor="middle">shift of the map along x</text>
<polyline class="line s1" points="56.0,60.0 77.7,60.2 99.4,61.5 164.5,72.3 273.0,100.5 490.0,134.5"/>
<polyline class="line s1" stroke-dasharray="5 4" points="56.0,60.0 77.7,60.3 99.4,61.8 164.5,75.2 273.0,108.9 490.0,145.8"/>
<circle class="dot s1" cx="56.0" cy="60.0" r="4"><title>precision at 5 cm, shift 0 cm: 0.823 measured</title></circle>
<circle class="dot s1" cx="77.7" cy="60.2" r="4"><title>precision at 5 cm, shift 1 cm: 0.823 measured</title></circle>
<circle class="dot s1" cx="99.4" cy="61.5" r="4"><title>precision at 5 cm, shift 2 cm: 0.817 measured</title></circle>
<circle class="dot s1" cx="164.5" cy="72.3" r="4"><title>precision at 5 cm, shift 5 cm: 0.772 measured</title></circle>
<circle class="dot s1" cx="273.0" cy="100.5" r="4"><title>precision at 5 cm, shift 10 cm: 0.653 measured</title></circle>
<circle class="dot s1" cx="490.0" cy="134.5" r="4"><title>precision at 5 cm, shift 20 cm: 0.511 measured</title></circle>
<polyline class="line s2" points="56.0,32.7 77.7,32.7 99.4,32.9 164.5,34.4 273.0,45.6 490.0,81.1"/>
<polyline class="line s2" stroke-dasharray="5 4" points="56.0,32.7 77.7,32.7 99.4,32.9 164.5,34.7 273.0,48.9 490.0,90.6"/>
<circle class="dot s2" cx="56.0" cy="32.7" r="4"><title>precision at 10 cm, shift 0 cm: 0.938 measured</title></circle>
<circle class="dot s2" cx="77.7" cy="32.7" r="4"><title>precision at 10 cm, shift 1 cm: 0.938 measured</title></circle>
<circle class="dot s2" cx="99.4" cy="32.9" r="4"><title>precision at 10 cm, shift 2 cm: 0.938 measured</title></circle>
<circle class="dot s2" cx="164.5" cy="34.4" r="4"><title>precision at 10 cm, shift 5 cm: 0.931 measured</title></circle>
<circle class="dot s2" cx="273.0" cy="45.6" r="4"><title>precision at 10 cm, shift 10 cm: 0.884 measured</title></circle>
<circle class="dot s2" cx="490.0" cy="81.1" r="4"><title>precision at 10 cm, shift 20 cm: 0.735 measured</title></circle>
<line class="line s2" x1="498" x2="512" y1="81.1" y2="81.1"/><text class="lab" x="518" y="85.1">at 10 cm</text>
<line class="line s1" x1="498" x2="512" y1="134.5" y2="134.5"/><text class="lab" x="518" y="138.5">at 5 cm</text>
<text class="tick" x="498" y="252">dashed: predicted</text>
</svg>
<!-- /generated:fig12-1-chart -->
<figcaption><b>Figure 12.1.</b> Precision of the map at 5 and 10 cm as it is shifted along <i>x</i>: measured (solid) and predicted from the unshifted map and the survey's local planes (dashed). Code: <code>labs/ch12/evaluate.py</code>, <code>chart.py</code>.</figcaption>
</figure>

<!-- generated:fig12-1-table -->
| Shift | precision at 5 cm, measured | predicted | precision at 10 cm, measured | predicted | accuracy, measured | predicted |
|---:|---:|---:|---:|---:|---:|---:|
| 0 cm | 0.823 | 0.823 | 0.938 | 0.938 | 5.32 cm | 5.32 cm |
| 1 cm | 0.823 | 0.822 | 0.938 | 0.938 | 5.33 cm | 5.34 cm |
| 2 cm | 0.817 | 0.816 | 0.938 | 0.937 | 5.38 cm | 5.41 cm |
| 5 cm | 0.772 | 0.760 | 0.931 | 0.930 | 5.74 cm | 5.86 cm |
| 10 cm | 0.653 | 0.618 | 0.884 | 0.870 | 6.69 cm | 7.00 cm |
| 20 cm | 0.511 | 0.463 | 0.735 | 0.695 | 8.97 cm | 9.75 cm |
<!-- /generated:fig12-1-table -->

The cause was tested on the smoke run's map, where G1 failed the same way (0.781 measured, 0.753 predicted at 10 cm). The first guess was that a shifted point can find a nearer survey point on another surface, which a single plane cannot know about. That guess was wrong: only 1.3 % of points changed to a survey point more than 15 cm from the old one, and they account for 0.001 of the 0.027 gap. The gap belongs to the plane model itself. A third of the points have survey neighbourhoods that are not planar (the smallest eigenvalue holds 1 % or more of the spread): corners, edges, foliage, gravel. They account for 0.021 of the gap. On the planar two thirds the prediction is still low, by 0.009, which is 0.006 of the total.

So the metric responds to a known error in the direction and roughly the amount geometry says it should, and it is more forgiving than a plane model where the scene is not made of planes. The check stays failed as written; the diagnosis is in `labs/ch12/diag_g1.py`.

The table also says how little the metric sees of small errors. A 1 cm translation of the entire map lowers precision at 5 cm by 0.0006. Chapter 13 measures how much the score moves when nothing changes at all. A 1 cm error turns out to be below the smallest difference this sequence can show.

## Run it yourself

```bash
git clone https://github.com/ori-drs/oxford_spires_dataset <official repo>
git -C <official repo> checkout b456e1e
SPIRES_ROOT=<dataset root> python -W error -m labs.ch12.evaluate runs/ch12/evaluate <official repo> --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch12.evaluate runs/ch12/evaluate <official repo>
SPIRES_ROOT=<dataset root> python -W error -m labs.ch12.diag_g1 runs/ch12/diag_g1
python labs/ch12/chart.py runs/ch12
```

The lab needs Open3D, for the official crop and voxel filter, and it loads the official `eval.py` from the cloned repository without installing it. The full run took 9 min 20 s on the course's compute server with 16 processes, and its peak memory was 13.4 GB, most of it the survey's k-d tree. The records of the published run are in `results/ch12/`. Values to compare:

| File and key | Value |
|---|---|
| `evaluate/full/evaluate.json`, `map_points_1cm` | 19939788 |
| `evaluate/full/evaluate.json`, `official["0.05"].precision` | 0.822800 |
| `evaluate/full/evaluate.json`, `official["0.05"].recall` | 0.725283 |
| `evaluate/full/evaluate.json`, `G1.max_abs_diff` | 0.035148 |

## Exercises

1. **By hand.** A map has 1,000 points, 900 of them within 5 cm of the survey. The survey has 10,000 points, 4,000 of them within 5 cm of the map. Give precision, recall and F-score at 5 cm.
   *Answer: 0.9, 0.4 and $2 \cdot 0.36 / 1.3 = 0.554$*
2. **Hausdorff.** The lab's map has a Hausdorff distance of 64.5 m to the survey. What does that number say about the map?
   *Answer: that one point, in one of the two sets, is 64.5 m from the other set. Nothing about the rest. One stray point sets it, which is why the course does not use it to compare methods*
3. **Which wall.** The map is shifted 5 cm along $x$. A point lies exactly on a wall whose normal is $(0, 1, 0)$. What is its distance to the survey after the shift, by the plane model? And for a wall with normal $(1, 0, 0)$?
   *Answer: 0, since it slides along the wall; 5 cm, which fails a strict 5 cm threshold*
4. **Voxels.** On a flat wall, a map is filtered to 10 cm voxels whose means fall on a regular 10 cm grid in the wall's plane. What is the largest distance from a survey point on that wall to the nearest map point?
   *Answer: half the diagonal of a 10 cm square, $5\sqrt{2} = 7.1$ cm*
5. **Recall that cannot rise.** Using the region table, what is the highest recall at 5 cm against the whole survey that a reconstruction from this walk could plausibly reach?
   *Answer: about 0.88, if it reached every survey point within 15 m of the path (56.8 of 64.6 million) and nothing beyond. A method can see further than 15 m, so this is a guide rather than a bound*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Tao, Y. et al. (2025). The Oxford Spires Dataset. *International Journal of Robotics Research*. [doi:10.1177/02783649251369905](https://doi.org/10.1177/02783649251369905). Section 6.2 and the benchmark code at github.com/ori-drs/oxford_spires_dataset, commit `b456e1e`. [R] for the metric code, [P] for the octree filter
- Knapitsch, A., Park, J., Zhou, Q.-Y. and Koltun, V. (2017). Tanks and Temples: benchmarking large-scale scene reconstruction. *ACM Transactions on Graphics* 36(4). [doi:10.1145/3072959.3073599](https://doi.org/10.1145/3072959.3073599). Precision, recall and F-score at a threshold. [P]
- Aanæs, H., Jensen, R. R., Vogiatzis, G., Tola, E. and Dahl, A. B. (2016). Large-scale data for multiple-view stereopsis. *International Journal of Computer Vision* 120(2), 153–168. [doi:10.1007/s11263-016-0902-9](https://doi.org/10.1007/s11263-016-0902-9). The DTU accuracy and completeness. [P]
- Sturm, J. et al. (2012). A benchmark for the evaluation of RGB-D SLAM systems. *IEEE/RSJ IROS*, 573–580. [doi:10.1109/IROS.2012.6385773](https://doi.org/10.1109/IROS.2012.6385773). The paper formalises ATE and RPE for its benchmark. [P]
- Hornung, A., Wurm, K. M., Bennewitz, M., Stachniss, C. and Burgard, W. (2013). OctoMap: an efficient probabilistic 3D mapping framework based on octrees. *Autonomous Robots* 34(3), 189–206. [doi:10.1007/s10514-012-9321-0](https://doi.org/10.1007/s10514-012-9321-0). [P]

## State of this chapter

| Item | Status |
|---|---|
| 12.1–12.3 distances, metrics, official pipeline | written; official code read at commit `b456e1e`, its import error recorded |
| 12.4 recall by region | measured on the full map |
| 12.5 sampling | measured at 1, 2, 5 and 10 cm voxels |
| 12.6 structure classes | not done: Chapter 5's labels are provisional |
| 12.7–12.8 | written; values from Chapter 10 |
| Lab | E0 and E1 pass; **G1 fails** (plane model at non-planar points, cause tested on the smoke map) |
| Official octree filter | not reproduced: it needs the individual survey scans and a compiled extension |
| Exercises | answers checked by hand |
| Re-run from a clean clone of commit `917f131` | smoke, full and diagnostic outputs byte-identical; 56 tests pass |
