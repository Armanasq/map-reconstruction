# 16. Surfaces from points

Chapter 15 left a map of 172 million points. A point has no extent, so nothing in that map says that a wall continues between two returns or ends at a doorway. A surface makes that claim. This chapter builds surfaces three ways from the same points, and asks whether the claim makes the map agree with the survey more often or less.

The three methods start from different assumptions. Poisson reconstruction assumes that the points bound a solid. Ball pivoting assumes that the points are dense enough for a ball of a given size not to fall through. Visibility meshing assumes that the space each beam crossed is empty. The lab measures what each assumption costs on a walk through a college.

## 16.1 The input

The lab rebuilds the map of Chapter 15 rather than reading it, because one quantity is missing there: where each point was seen from. All three methods need it. Poisson needs normals turned outward, ball pivoting needs them turned consistently, and visibility meshing needs the beam itself. Each return is placed with the pose at its own time, as in Chapters 14 and 15. The returns are then reduced to 5 cm voxels. Each voxel keeps the mean position of its returns, the mean position of the sensor that saw them, and their count.

The 202,706,152 returns of Chapter 15 fall into 23,715,980 voxels of 5 cm. A third of them, 7.8 million, hold a single return.

The 5 cm voxel is the evaluation threshold of Chapter 12, and it keeps the largest tile small enough for every method to triangulate in memory. The voxel map is also the control: every surface is compared with the points it was built from.

The site is cut into 25 m squares with 2 m of overlap. Each method meshes each square on its own, and a triangle is kept in the square that holds its centroid. Every setting below is a multiple of the voxel size, fixed before the first scored run.

## 16.2 Poisson reconstruction

Poisson reconstruction reads oriented points as samples of the gradient of a solid's indicator function, which is 1 inside and 0 outside. It solves for the function whose gradient best matches them and extracts a level set (Kazhdan and Hoppe, 2013, Sec. 3). The screened version adds a term that pulls the function towards its level at the points themselves. Without it the solution is smoother than the data (Kazhdan and Hoppe, 2013, Sec. 1).

The output is watertight by construction. A walk around a college does not sample a solid, though. It samples the inside faces of courtyards, the ground, and whatever stood near the path. Where nothing was seen, Poisson still closes the surface, with smooth sheets over the sky and under the ground. The common remedy is to cut away the parts far from any point. The lab reports both: `poisson`, the mesh as solved, and `poisson_trim`, the same mesh without triangles that have a vertex more than 10 cm (two voxels) from every point. Normals come from the 20 nearest voxels and point towards each voxel's mean sensor position. The octree depth is 10, cells of about 3 cm on a 29 m square.

## 16.3 Ball pivoting

Ball pivoting rolls a ball of radius $\rho$ over the points. Three points that the ball touches with no other point inside form a triangle, and the ball pivots around each edge until it touches a new point (Bernardini et al., 1999). It never invents a point. Its assumption is about density. A ball of radius $\rho$ can rest on three points only if the circle through them has a radius of at most $\rho$, so where neighbouring points are more than about $2\rho$ apart the ball falls through and leaves a hole. Open3D takes a list of radii and runs them from small to large, so a larger ball can close what a smaller one left. The lab uses 5, 10 and 20 cm, one, two and four voxels.

Moving least squares, the other method the course outline lists here, fits a local polynomial surface around each point and projects the point onto it. It smooths points rather than connecting them, so it produces no mesh of its own, and it is not part of the lab.

## 16.4 Visibility from Delaunay tetrahedra

The third method uses the one fact that the other two ignore: a beam from the sensor to a point crossed empty space. The points are joined into Delaunay tetrahedra. Each tetrahedron is then labelled empty or full, and the surface is the set of faces between an empty and a full one. The labelling is a minimum cut of a graph whose nodes are the tetrahedra (Labatut et al., 2009, as described by Jancosek and Pajdla, 2014, Sec. 6). Every tetrahedron a beam crosses gains evidence of being empty, the tetrahedron just behind the point gains evidence of being full, and every face the beam crosses costs something to cut. A small constant cost on every face keeps the surface from fraying.

Two details decide whether this works on a LiDAR map. Free-space support is counted over every tetrahedron a beam intersects (Jancosek and Pajdla, 2014, Eq. 1). The lab samples each beam every centimetre over the last metre before its point, a fifth of the voxel size and finer than most tetrahedra. Its first version sampled every 2.5 cm, and it failed the known-answer check below. Second, a voxel seen in many sweeps carries many beams, so each beam is weighted by its voxel's return count. Points on a box 1 m outside each square give the space behind a wall tetrahedra of its own. Faces that touch them are dropped.

Where no beam passed, nothing marks space as empty, and the cut may close it. Jancosek and Pajdla (2014, Sec. 3) call the surfaces that appear at the edges of what the sensors saw "hallucinations", and the method makes no attempt to remove them.

## 16.5 Scores against the survey

Each mesh is sampled at random, one point per 4 cm² of area on average, and scored as Chapter 15 scored the map. Precision is the share of samples within 5 cm of the survey. Recall is the share of survey points within 15 m of the path that have a sample within 5 cm. The voxel map is scored the same way, one point per voxel, and every surface is compared with it by the paired block bootstrap of Chapter 13 over 10 m squares.

<figure class="plate">
<img src="../assets/ch16/scores.webp#only-light" alt="Two panels. Left, a dot plot of four surfaces with precision and recall differences from the control and 95 % intervals. All four lie left of zero on both measures. Poisson, ball pivoting and visibility lose between 0.22 and 0.26 in precision. Trimmed Poisson loses 0.016, with an interval that reaches zero. Recall falls by about 0.04 for Poisson, trimmed Poisson and visibility, and by 0.36 for ball pivoting. Right, the control's precision against the number of sweeps on a log axis. Counted once per voxel it falls from 0.81 at 69 sweeps to 0.55 at 6,825. Weighted by returns it stays between 0.83 and 0.84." loading="lazy">
<img src="../assets/ch16/scores-dark.webp#only-dark" alt="Two panels. Left, a dot plot of four surfaces with precision and recall differences from the control and 95 % intervals. All four lie left of zero on both measures. Poisson, ball pivoting and visibility lose between 0.22 and 0.26 in precision. Trimmed Poisson loses 0.016, with an interval that reaches zero. Recall falls by about 0.04 for Poisson, trimmed Poisson and visibility, and by 0.36 for ball pivoting. Right, the control's precision against the number of sweeps on a log axis. Counted once per voxel it falls from 0.81 at 69 sweeps to 0.55 at 6,825. Weighted by returns it stays between 0.83 and 0.84." loading="lazy">
<figcaption><b>Figure 16.1.</b> Left, each surface's precision and recall at 5 cm minus those of the 5 cm voxels it was built from, with 95 % intervals from the paired block bootstrap. Right, the precision of the voxels themselves as sweeps are added, with each voxel counted once and weighted by its returns. Code: <code>labs/ch16/surfaces.py</code>, <code>diag_points.py</code>, <code>chart.py</code>.</figcaption>
</figure>

<!-- generated:scores-table -->
| Surface | samples | precision at 5 cm | recall at 5 cm | precision − control (se) | recall − control (se) |
|---|---:|---:|---:|---:|---:|
| 5 cm voxels (control) | 23,715,980 | 0.553 | 0.905 |  |  |
| Poisson | 159,183,484 | 0.296 | 0.870 | -0.258 (0.012) | -0.035 (0.003) |
| Poisson, trimmed | 86,309,713 | 0.537 | 0.868 | -0.016 (0.009) | -0.037 (0.003) |
| ball pivoting | 72,996,012 | 0.336 | 0.543 | -0.217 (0.008) | -0.362 (0.017) |
| visibility | 179,437,879 | 0.331 | 0.866 | -0.222 (0.016) | -0.038 (0.003) |
<!-- /generated:scores-table -->

No surface agrees with the survey more often than the points it was built from. Trimmed Poisson comes closest. Its precision is 0.016 lower, inside the 0.025 that this comparison can detect, so the two cannot be told apart. Its recall is 0.037 lower, and that difference is real. The untrimmed Poisson mesh, ball pivoting and the visibility mesh lose 0.22 to 0.26 of precision. Ball pivoting also loses 0.36 of recall, keeping a little over half of it.

Trimming removed 4.5 % of the Poisson triangles and 46 % of the sampled area. The triangles it removed are the large ones that close the surface over parts of the site nobody scanned, which is the closed-surface assumption of 16.2 at work. The visibility mesh has the largest area of all, 179 million samples against 86 million for trimmed Poisson. That is what Jancosek and Pajdla's hallucinations would look like, but the lab did not separate them from the rest. Why Poisson, trimmed or not, and the visibility mesh each lose 0.035 to 0.038 of recall was not tested.

### The control

The control itself scores 0.553, against 0.807 for Chapter 15's 1 cm map and 0.814 for this lab's smoke run on 60 sweeps. That gap had to be explained before any comparison with it meant anything. The suspicion, written down before the test, was weighting. A voxel on a wall collects returns from thousands of sweeps and still counts once. A voxel that a passer-by, a branch or the edge of a window touched once also counts once. The more sweeps a map holds, the more such voxels it gathers, while the walls only grow denser. `labs/ch16/diag_points.py` rebuilt the voxel map from every 100th, 20th and 4th sweep and from all of them. Counted once per voxel, precision fell from 0.813 to 0.769, 0.670 and 0.553. Weighted by each voxel's returns, it stayed between 0.831 and 0.837. On the full map a third of the voxels hold one return, and 29 % of those are within 5 cm of the survey, against 68 % of the rest. Both predictions held.

The comparisons above are still fair, because every surface was built from the same voxels and scored against the same survey. The surfaces just inherit the voxel map's stray voxels. Poisson, ball pivoting and the visibility cut as run here give a voxel seen once the same say as a voxel seen ten thousand times. Only the visibility method weighs its beams by return count, and its free-space evidence comes from the same sparse beams. Removing stray returns before meshing is what Chapter 17 does with free space.

## The lab

`labs/ch16/surfaces.py` builds the voxel map, meshes it three ways on 25 m squares, samples the meshes and scores them. Its checks, written before the first scored run:

- R1 reproduces Chapter 15's smoke map with 1 cm voxels: 1,484,030 returns in 1,426,946 voxels
- A1 is accounting: the returns read, written to squares and counted in the voxels all equal 202,706,152
- M1, a known answer: trimmed Poisson on a sphere of radius 1 m, 20,000 points with 2 mm noise, puts 99 % of its samples within 5 mm of the sphere and covers 99 % of it
- M2, the same sphere with ball pivoting: 99 % within 5 mm, 95 % covered
- M3, a known answer for the visibility method: a 4 × 4 × 3 m room with a cluster of 300 points in front of one wall, seen once, while later sweeps see the wall through it. The mesh keeps the walls (99 % of samples within 1 cm, 95 % covered) and drops the cluster (no sample within 10 cm of its centre)

All five pass on the smoke run of 60 sweeps, and M1 to M3 and A1 on the full run. M1 and M2 sample the sphere's mesh every 1 mm. They first sampled it every 2 cm against a 5 mm tolerance, which scored a complete surface at 0.18. M3 failed three times before it passed. There were no tetrahedra behind the walls until points on an enlarged box were added. Each voxel cast one beam however often it was seen until beams were weighted by return count. With beams sampled every 2.5 cm, small tetrahedra next to the cluster were crossed by no beam and stayed full (`labs/ch16/diag_m3.py` still reproduces that). Sampling every fifth of the point spacing, as the free-space support of Jancosek and Pajdla (2014, Eq. 1) requires, passed M3 with the criterion unchanged: walls 100 % within 1 cm and the nearest sample 0.50 m from the cluster's centre.

Open3D's Poisson solver prints "bad average roots: N" on some squares. In PoissonRecon's source, this counts vertices whose interpolated position fell outside their octree edge and was clamped to the edge's end. Each moves by at most one finest cell, about 3 cm, and N was 1 to 11 per square among up to ten million triangles.

## Run it yourself

```bash
SPIRES_ROOT=<dataset root> python -W error -m labs.ch16.surfaces runs/ch16/surfaces --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch16.surfaces runs/ch16/surfaces
SPIRES_ROOT=<dataset root> python -W error -m labs.ch16.diag_points runs/ch16/diag/diag_points.json
python labs/ch16/chart.py runs
```

The full run meshes 52 squares. The largest holds 2.8 million voxels, and the visibility method needs 12 GB for it, most of it in the Delaunay triangulation. The squares are therefore scheduled against a memory budget, two at a time at most for the large ones, and the run needs about 20 GB in all. The published run took three and a half hours on the course's compute server, with one thread per process and another chapter's run sharing the machine: 5 minutes to build the voxel map, 3 hours of meshing and 26 minutes of scoring. The meshing time summed over squares was 74 minutes for Poisson, 18 for ball pivoting and 149 for visibility. An earlier run of the same code with more threads took two and a half hours. The records of the published run are in `results/ch16/`. Values to compare:

| File and key | Value |
|---|---|
| `surfaces/full/surfaces.json`, `scores.points.samples` | 23715980 |
| `surfaces/full/surfaces.json`, `scores.points.precision` | 0.553077 |
| `surfaces/full/surfaces.json`, `scores.poisson_trim.precision` | 0.537283 |
| `surfaces/full/surfaces.json`, `scores.visibility.precision` | 0.331429 |
| `surfaces/full/surfaces.json`, `triangles.visibility` | 18849908 |
| `diag/diag_points.json`, `1.weighted` | 0.837316 |

## Exercises

1. Trimming removed 4,197,256 of the 93,463,520 Poisson triangles. The untrimmed mesh gave 159,183,484 samples and the trimmed one 86,309,713, at the same density. What share of the area did trimming remove, and what does the gap between the two shares say about the triangles removed?
   *Answer: $1 - 86.31/159.18 = 45.8\,\%$ of the area with 4.5 % of the triangles, so the removed triangles are on average about 18 times larger than the ones kept*
2. A third of the voxels, 32.9 %, hold one return, and 29.0 % of those are within 5 cm of the survey. The control's precision is 0.553. What is the precision of the other voxels?
   *Answer: $(0.553 - 0.329 \times 0.290)/0.671 = 0.682$, as `diag_points.py` reports*
3. The standard error of the precision difference between trimmed Poisson and the control is 0.0089. What is the smallest difference this comparison detects with 80 % power at the 5 % level, and is the measured −0.016 one?
   *Answer: $2.8 \times 0.0089 = 0.025$, so −0.016 is not detectable*
4. Ball pivoting with radii up to 20 cm lost 0.36 of recall. Using 16.3, what spacing between neighbouring voxels can the largest ball still bridge, and where on a walk through a college would you expect the voxel map to be sparser than that?
   *Expected answer, not measured: about 40 cm. Far from the path, on surfaces seen at grazing angles, and high on façades*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Kazhdan, M. and Hoppe, H. (2013). Screened Poisson surface reconstruction. *ACM Transactions on Graphics* 32(3), article 29. [doi:10.1145/2487228.2487237](https://doi.org/10.1145/2487228.2487237). Run through Open3D. [R]
- Bernardini, F., Mittleman, J., Rushmeier, H., Silva, C. and Taubin, G. (1999). The ball-pivoting algorithm for surface reconstruction. *IEEE Transactions on Visualization and Computer Graphics* 5(4), 349–359. Run through Open3D. [R]
- Labatut, P., Pons, J.-P. and Keriven, R. (2009). Robust and efficient surface reconstruction from range data. *Computer Graphics Forum* 28(8), 2275–2290. [doi:10.1111/j.1467-8659.2009.01530.x](https://doi.org/10.1111/j.1467-8659.2009.01530.x). The graph the visibility method follows. The paper could not be obtained, and the lab follows its description in Jancosek and Pajdla (2014). [P]
- Jancosek, M. and Pajdla, T. (2014). Exploiting visibility information in surface reconstruction to preserve weakly supported surfaces. *International Scholarly Research Notices* 2014, 798595. [doi:10.1155/2014/798595](https://doi.org/10.1155/2014/798595). Free-space support counted over every tetrahedron a line of sight crosses (Eq. 1), and the hallucinations at the edges of visibility cones. Their interface classifier is not implemented. [I] in part
- Zhou, Q.-Y., Park, J. and Koltun, V. (2018). Open3D: a modern library for 3D data processing. arXiv:1801.09847. [R]

## State of this chapter

| Item | Status |
|---|---|
| 16.1–16.4 | written. Moving least squares described, not run |
| 16.5 | scored on the full map. No surface beats the points it was built from. The control's low precision was explained by test (voxels counted once) |
| Lab | R1, A1, M1, M2 and M3 pass. M3 passed after three failures, each with its cause found and recorded |
| Figure | Figure 16.1 |
| Exercises | answers 1–3 checked by hand, 4 marked as expected |
| Re-run from a clean clone of commit `e320659` | smoke and full scores identical in every digit to the first run, and the diagnostic byte-identical. Only the timings differ. M1, M2, M3 and A1 pass; Poisson printed "bad average roots" on 10 squares (1 to 11 each); 69 tests pass |
