# 18. Truncated signed distance fusion

Chapter 16 built surfaces from points and found that none of them agreed with the survey more often than the points did. Chapter 17 used the space each beam crossed and found that counting returns removed clutter better than free space did. This chapter does both at once, in the way most dense mapping systems do. Every return leaves a short ramp of signed distances in the voxels around its end point, the ramps of all returns are averaged, and the surface is where the average changes sign. The question is whether that surface agrees with the survey more often than the 5 cm voxels of Chapter 16, built from the same returns.

## 18.1 Signed distance functions and their zero level set

A signed distance function gives, for every point of space, its distance to the nearest surface, positive on one side and negative on the other. The surface is its zero level set. Unlike a point cloud, the function says something about every point of space, and unlike a mesh it needs no decision about which points connect. A volume that stores it at voxel centres stores the surface implicitly. The surface can be recovered at any time by finding where the stored values change sign, and averaging many noisy estimates of the function averages the surface.

The convention here is the one of Curless and Levoy (1996) and VDBFusion (Vizzo et al., 2022): positive in front of the surface, on the sensor's side, negative behind it.

## 18.2 Projective and non-projective distance along a ray

A return does not measure the distance from a voxel to the surface. It measures the range along one beam. Every practical fusion therefore estimates the distance from the beam alone, and there are two common ways.

The projective distance is measured along the beam: the range of the return minus the distance from the sensor to the voxel centre, projected onto the beam. KinectFusion uses it (Newcombe et al., 2011, Eq. 6), as Chapter 1's fusion did. For a surface seen at an angle it overestimates the distance to the surface, by a factor of one over the cosine of the angle of incidence, but it is zero where the beam meets the surface. The SLAM Handbook's chapter on dense maps puts it this way: "the projective distance overestimates the Euclidean distance, its zero crossings (the estimated surface) remain correct" (Reijgwart et al., 2026, Sect. 5.2).

The other is the straight-line distance from the voxel centre to the end point, signed by which side of the end point the voxel lies on along the beam. This is what VDBFusion computes (`ComputeSDF` in its `VDBVolume.cpp`), although the paper describes it as "the projective signed distance ... from the point to the center of each voxel" (Vizzo et al., 2022, Sect. 4.2). For a voxel on the beam the two agree. For a voxel beside the beam, the straight-line distance to a single end point is larger than its distance to the surface, and it does not vanish anywhere on the surface except at the end point itself.

The lab fuses with both. On a noise-free plane seen obliquely, the projective distance puts the surface 0.4 mm behind its true position and the straight-line distance 2.7 mm behind it. Both are small against the 5 cm tolerance of the scores. Whether they differ on the map is part of the question in 18.5's lab.

## 18.3 Truncation and weighting

Far from a surface, one beam says little about the distance to the nearest surface: the nearest surface may be another wall the beam never saw. Every fusion therefore keeps the distances only within a band around each end point, the truncation distance. In front of the surface a voxel's value is clipped to the band's edge, and behind it the beam says nothing once it is more than the band behind its end point. KinectFusion drops such updates (Eq. 9), as do VDBFusion and the lab. The band must be wider than the noise, or noisy returns fall outside it, and narrower than the thinnest object, or the two sides of a wall interfere. Curless and Levoy (1996, Sect. 3) describe the same trade-off for the weight behind the surface: it "should persist far enough behind the surface to ensure that all distance ramps will contribute in the vicinity of the final zero crossing", and no further. The lab uses 15 cm, three voxels, as Chapters 1 and 2 did.

Each update can carry a weight. Curless and Levoy weight a sample by the cosine of the angle between the beam and the surface, because grazing samples are the least reliable, and Chapter 2 showed that this weight reduces the error a sphere's grazing rays cause, enough to pass its test at 10 cm but not at 20 cm. VDBFusion takes the weight as a function supplied at run time (Vizzo et al., 2022, Sect. 4.4). The lab uses a constant weight of one, so each voxel holds the plain mean of its updates.

## 18.4 The weighted running average as a least-squares estimate

Each voxel keeps two numbers, the weighted mean $D$ of its updates and their total weight $W$. A new update $d$ with weight $w$ changes them by

$$D \leftarrow \frac{W D + w d}{W + w}, \qquad W \leftarrow W + w,$$

which is the update of Curless and Levoy (1996, Eq. 3 and 4). Along one beam direction the zero crossing of the averaged ramps falls at the weighted mean of the measured ranges, $R = \sum w_i r_i / \sum w_i$ (their Eq. 5), "which is what one would expect for a least squares minimization". With independent Gaussian range noise of standard deviation $\sigma$ and equal weights, the mean of $n$ ranges is the maximum-likelihood estimate of the true range and has standard error $\sigma / \sqrt{n}$. The lab checks this on a plane seen through 1 cm of range noise by about a hundred returns per 5 cm column. With the projective distance the median distance of the fused surface from the plane is 0.68 mm. A mean with a standard error of 1 mm is off by a median of 0.67 mm, so the fusion averages the noise as the formula says. With the straight-line distance the median is 2.1 mm, which is the bias of 18.2 and not the noise.

The estimate is a mean, so it is no more robust than a mean. A voxel seen ten thousand times on a wall averages its noise away. A voxel seen once by a beam that grazed a window frame keeps that one value, and it meshes as readily as the wall.

## 18.5 Space carving inside the fusion

Truncation leaves every voxel more than the band in front of an end point untouched. VDBFusion can instead update every voxel from the sensor to the end point, giving the free space along the beam the truncated value $+\tau$ (Vizzo et al., 2022, Sect. 4.3). A voxel that once held part of a passer-by is then pulled positive by every later beam through it, and its surface disappears from the mesh. This is Chapter 17's carving inside the average rather than as a separate filter, and the authors note that it "will highly impact the system's runtime performance": each beam updates hundreds of voxels instead of six. The lab does not carve. Chapter 17 found that free space at 10 cm removed good surfaces seen at a grazing angle more readily than transients, and a carving fusion averages the same evidence.

## 18.6 Extracting a mesh: marching cubes, its ambiguities and its resolution limits

Marching cubes (Lorensen and Cline, 1987) visits every cube of eight neighbouring voxel centres, looks up which of its corners are negative, and places triangles whose vertices lie on the cube's edges, at the point where linear interpolation between the two corner values is zero. Some sign patterns allow more than one surface through the same cube, a face with two diagonal negative corners for instance, and the original table resolves them inconsistently between neighbouring cubes, which can leave holes. The lab uses scikit-image's implementation of Lewiner et al. (2003), whose case table is built to give neighbouring cubes a consistent topology.

The vertex positions are interpolated, so a surface can be placed far more finely than the voxel size. On Chapter 2's sphere the lab's mesh at 5 cm has a median radial error of 2.4 mm. What cannot be recovered is detail between voxel centres: two surfaces closer than about two voxels share their ramps and merge, and an object thinner than a voxel has no voxel behind it to turn negative. At 5 cm that covers railings, wires, window bars and most branches.

The lab keeps a triangle only where both voxels of every edge it crosses were updated, as Chapter 1 did. Without that rule, an untouched voxel, which holds $+\tau$ by default, next to the negative band behind a surface would add a second surface behind the real one.

## 18.7 Sparse volumes with OpenVDB

A dense grid of 5 cm voxels over the survey's box would have 45 billion voxels, and the lab updates about 62 million of them, 0.14 %. Sparse volumes store only the voxels that hold data. OpenVDB, which VDBFusion is built on, stores them in a tree of fixed depth whose leaves hold $8 \times 8 \times 8$ voxels. Unlike an octree, whose depth grows with the detail, every voxel is the same number of steps from the root, and neighbouring voxels share a leaf (Vizzo et al., 2022, Sect. 3 and Fig. 2). The lab does without it. It works in Chapter 16's 25 m squares and keeps each square's voxels in a sorted array of packed keys, as Chapter 17 kept its tracked cells, and meshes blocks of $20^3$ voxels one at a time.

<figure>
<img src="../assets/ch18/fusion.webp#only-light" alt="Two panels. Left, bars of the median error of the fused mesh on two known surfaces: on the sphere 2.45 mm for the straight-line distance and 2.75 mm for the projective distance, under a 5 mm criterion; on the noisy plane 2.11 mm and 0.68 mm, against a 2 mm criterion that the straight-line distance misses. Right, on the whole walk, each fused mesh minus the 5 cm voxel means: precision about +0.04 and recall about −0.06 for both distances, and the projective minus the straight-line mesh close to zero on both.">
<img src="../assets/ch18/fusion-dark.webp#only-dark" alt="Two panels. Left, bars of the median error of the fused mesh on two known surfaces: on the sphere 2.45 mm for the straight-line distance and 2.75 mm for the projective distance, under a 5 mm criterion; on the noisy plane 2.11 mm and 0.68 mm, against a 2 mm criterion that the straight-line distance misses. Right, on the whole walk, each fused mesh minus the 5 cm voxel means: precision about +0.04 and recall about −0.06 for both distances, and the projective minus the straight-line mesh close to zero on both.">
<figcaption><b>Figure 18.1.</b> Left, the median distance of the mesh vertices from the true surface for the two known answers of the lab, with each check's limit dashed. Right, on the whole walk, precision and recall at 5 cm of each fused mesh minus Chapter 16's 5 cm voxel means, and of the two fused meshes against each other, with 95 % intervals from the paired block bootstrap.</figcaption>
</figure>

## The lab

`labs/ch18/fusion.py` fuses every return Chapter 16 used, 202,706,152 of them, into 5 cm voxels with a truncation of 15 cm, once with each distance of 18.2. Each return is placed with the pose at its own time and starts its ray at the sensor's position at that time. The voxels it updates are those a segment from 15 cm before to 15 cm beyond its end point passes through, found by Chapter 17's traversal. As in VDBFusion, a voxel more than 15 cm behind the end point is not updated, and a distance in front is clipped at 15 cm. Every update has weight 1, so each voxel holds the mean of its updates, and the fusion does not carve. Marching cubes runs on blocks of $20^3$ voxels with a one-voxel overlap and keeps a face only where both voxels of every edge it crosses were updated. The map is fused in Chapter 16's 25 m squares, each with the returns of its neighbours that end within 0.4 m of it, so that the voxels at its edges receive every update they would receive in one piece. The control is Chapter 16's 5 cm voxel means of the same returns, and both are scored with Chapter 16's `score()`. The minimum detectable effects, computed before the lab was written, were about 0.03 in precision and 0.008 in recall for a fused mesh against the control, and 0.024 in precision between the two distances. The checks, written before the first scored run:

- T1, a known answer: Chapter 2's sphere of radius 1 m, seen from twelve positions 4 m away with 40,000 exact rays each, fused at 5 cm. The median radial error of the mesh vertices is at most a tenth of a voxel, 5 mm, for each distance
- T2, a known answer from 18.4: a plane at z = 0.013 m seen from 3 m above with 1 cm of Gaussian range noise and about 100 returns per 5 cm column. The mean of $n$ samples has a standard error of $\sigma/\sqrt n$, 1 mm, so the median of $|z - 0.013|$ over the mesh vertices is at most 2 mm for each distance
- T3, the tiling: the plane of T2 fused in 2 m tiles with the halo gives the same voxel values as in one piece, to 10⁻⁹ m, and the same number of triangles
- A1, accounting: returns read, returns in the control and returns that updated at least one voxel all equal 202,706,152 on the full run
- R1, reproduction: the control's precision and recall equal Chapter 16's records to 10⁻¹²

Run alone before the first smoke run, T1 passed and T2 and T3 failed. T3 failed because range noise moved 1,182 of the plane's 640,000 end points just outside its 4 m square, into nine further 2 m tiles that the tiled run meshed and the one-piece reference did not. The comparison now covers the square's four tiles, and every other return is still used as halo. The tolerance is unchanged, but the set of voxels compared was narrowed after the failure, and the change is recorded here for that reason.

T2 failed for the straight-line distance only, at 2.11 mm against 2 mm, while the projective distance gave 0.68 mm. `diag_t2.py` repeats the plane without noise, on the same rays, traversal and meshing. The error stays, 2.7 mm behind the plane for the straight-line distance and 0.4 mm for the projective one, and each voxel still holds about 160 updates. The noise is therefore not the cause; the distance is. Off the ray, the straight-line distance from a voxel centre to one end point is larger than its distance to the plane, the ramps in front of the surface are too high, and their zero crossing is pulled behind it. This is a property of the distance VDBFusion uses, not a defect of the code, and T2 stays failed.

T1, T3, A1 and R1 pass on the smoke and the full run. On the full run the largest square held 23.5 million returns and 3.4 million voxels and needed 3.7 GB.

<!-- generated:fusion-table -->
| Map | voxels | triangles | samples | precision at 5 cm | recall at 5 cm | precision − control (se) | recall − control (se) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 cm voxel means (control) | | | 23,715,980 | 0.5531 | 0.9045 | | |
| fused, straight-line distance | 61,928,656 | 31,564,163 | 67,962,761 | 0.5929 | 0.8419 | +0.0398 (0.0086) | -0.0626 (0.0048) |
| fused, projective distance | 62,166,852 | 31,479,252 | 67,770,735 | 0.5928 | 0.8402 | +0.0397 (0.0087) | -0.0643 (0.0049) |
| projective − straight-line | | | | | | -0.0002 (0.0001) | -0.0017 (0.0001) |
<!-- /generated:fusion-table -->

Both fused meshes are more precise than the voxel means, by 0.040, and recall less of the survey, by 0.063 with the straight-line distance and 0.064 with the projective one. The gain in precision is 4.6 standard errors and the loss of recall 13, and both are larger than the minimum detectable effects. The distance makes no detectable difference to precision, and the projective mesh recalls 0.0017 less, which the paired bootstrap resolves but which is small against either difference to the control. On the 60 smoke sweeps the gain in precision was 0.105 and the loss of recall 0.029, so the smoke run overstated what fusion does on the whole walk.

The trade is not a favourable one. Chapter 17's filter that removes the points with the fewest returns, scored against the same control by the same function, raised precision by 0.198 for a loss of recall of 0.063, the same as the straight-line mesh's. That is a comparison of two records, not a paired test, and the lab does not test why the fused mesh loses recall where it does.

## Run it yourself

```bash
SPIRES_ROOT=<dataset root> python -W error -m labs.ch18.fusion runs/ch18/fusion --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch18.fusion runs/ch18/fusion
python -W error -m labs.ch18.diag_t2
python labs/ch18/chart.py runs
```

The lab needs Chapter 1's 4 cm survey. The full run fuses 52 squares, three at a time. The published run took 33 minutes on the course's compute server, scoring included, and the squares took 65 minutes summed over processes. An earlier run of the same code, with another chapter's run sharing the machine, took 50 minutes. It ran inside a 20 GB memory limit and peaked at 17.4 GB for the smoke run, the diagnostic and the full run together. The records of the published run are in `results/ch18/`. Values to compare:

| File and key | Value |
|---|---|
| `fusion/full/fusion.json`, `A1.touched_euclid` | 202706152 |
| `fusion/full/fusion.json`, `voxels.euclid` | 61928656 |
| `fusion/full/fusion.json`, `triangles.proj` | 31479252 |
| `fusion/full/fusion.json`, `scores.euclid.precision` | 0.592908 |
| `fusion/full/fusion.json`, `scores.proj.recall` | 0.840217 |
| `fusion/full/fusion.json`, `plane.euclid.median_abs_mm` | 2.105320 |

## Exercises

1. The survey's box would hold 45 billion 5 cm voxels and the lab updates 61.9 million. How much memory does each need with a 32-bit $D$ and a 32-bit $W$ per voxel, the sparse one also with a 64-bit key?
   *Answer: $45 \times 10^9 \times 8$ bytes $= 360$ GB dense, $61.9 \times 10^6 \times 16$ bytes $= 0.99$ GB sparse*
2. A beam meets a wall at 60° from its normal. What projective distance does a voxel 3 cm in front of the wall receive, and beyond what distance from the wall does the 15 cm truncation clip the projective values along this beam?
   *Answer: $3/\cos 60° = 6$ cm, and $15 \cos 60° = 7.5$ cm*
3. In T2 each voxel near the plane holds about 158 updates with 1 cm of range noise. What standard error does the mean of its updates have, and is the 2.1 mm of the straight-line distance noise?
   *Answer: $10/\sqrt{158} = 0.80$ mm. No: the error is the same without noise*
4. The paired standard error of the projective minus the straight-line mesh is 0.00012 in recall. What is the smallest difference the comparison detects, and how many times larger is the measured −0.0017?
   *Answer: $2.8 \times 0.00012 = 0.00034$, five times*
5. Chapter 17's return-count filter raised precision more than fusion did for the same loss of recall. Which of fusion's rules would you change first to remove a passer-by seen by a few beams, and what would it cost?
   *Expected answer, not measured: space carving of 18.5 or a minimum weight before meshing. Carving costs runtime and, after Chapter 17, surfaces seen at grazing angles. A minimum weight removes thin, rarely seen surfaces as well*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Curless, B. and Levoy, M. (1996). A volumetric method for building complex models from range images. *SIGGRAPH*. The running average (Eq. 3 and 4) with unit weights, and the zero crossing as a weighted mean of ranges (Eq. 5). [I]
- Vizzo, I., Guadagnino, T., Behley, J. and Stachniss, C. (2022). VDBFusion: flexible and efficient TSDF integration of range sensor data. *Sensors* 22(3), 1296. doi:10.3390/s22031296. The straight-line distance, followed through `ComputeSDF` in its `VDBVolume.cpp`, and the clipping behind and in front of the surface. Space carving and the VDB grid discussed. [I]
- Newcombe, R. A. et al. (2011). KinectFusion: real-time dense surface mapping and tracking. *ISMAR*. The projective distance (Eq. 6). [I]
- Reijgwart, V., Behley, J., Vidal-Calleja, T., Oleynikova, H., Ott, L., Stachniss, C. and Kim, A. (2026). Dense map representation. In Carlone, L., Kim, A., Barfoot, T., Cremers, D. and Dellaert, F. (eds.), *SLAM Handbook: From Localization and Mapping to Spatial Intelligence*, chapter 5. Cambridge University Press. Section 5.2 on the projective distance. [P]
- Lorensen, W. E. and Cline, H. E. (1987). Marching cubes: a high resolution 3D surface construction algorithm. *ACM SIGGRAPH Computer Graphics* 21(4), 163–169. [P]
- Lewiner, T., Lopes, H., Vieira, A. W. and Tavares, G. (2003). Efficient implementation of marching cubes' cases with topological guarantees. *Journal of Graphics Tools* 8(2). Cited as scikit-image cites it, and used through scikit-image. [P]
- Amanatides, J. and Woo, A. (1987). A fast voxel traversal algorithm for ray tracing. *Proceedings of Eurographics*, Amsterdam. The traversal of Chapter 17, reused. [P]
- Museth, K. (2013). VDB: high-resolution sparse volumes with dynamic topology. *ACM Transactions on Graphics* 32(3), article 27. doi:10.1145/2487228.2487235. The data structure of OpenVDB, not used. [P]

## State of this chapter

| Item | Status |
|---|---|
| 18.1–18.7 | written. Space carving and OpenVDB are described, not built |
| Lab | scored on the full walk. Both fused meshes raise precision by 0.040 and lower recall by 0.063 to 0.064 against the voxel means. The two distances differ by 0.0017 in recall and not detectably in precision |
| Checks | T1, T3, A1 and R1 pass. T2 fails for the straight-line distance, 2.11 mm against 2 mm, and the noise-free run of `diag_t2.py` shows the distance as the cause. T2 stays failed. T3's comparison was narrowed to the plane's four tiles after its first failure, tolerance unchanged |
| Figure | Figure 18.1, light and dark |
| Exercises | answers 1–4 checked by hand, 5 marked as expected |
| Re-run from a clean clone of commit `5d8e35e` | smoke and full scores and every check identical in every digit to the first run. Only the timings and memory peaks differ. T1, T3, A1 and R1 pass, and T2 fails as before. `diag_t2.py` prints the same errors. 73 tests pass |
