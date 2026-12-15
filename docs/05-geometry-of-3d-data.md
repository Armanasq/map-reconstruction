# 5. Geometry of 3D data

Every later chapter scores a map against the laser survey of Keble College, and an average over the whole survey hides where the errors are. A LiDAR map can be within 2 cm on the walls and 10 cm out on a hedge, and the average reports something in between that describes neither. So this chapter gives every survey point a label for the kind of structure it sits on: planar, edge, thin or vegetated. The labels go into `results/ch05/classify/full/labels.npz`, and from Chapter 12 on every error is also reported per class.

Making the labels needs most of the geometry the course uses: neighbourhoods, which need a spatial index; principal component analysis of a neighbourhood; filters that remove points; and, for meshes, the distance from a point to a triangle. Each is built and measured on the same 15,658,781 survey points.

The labels also failed one of their three checks. Section 5.4 and the lab explain why, and why they were published anyway.

<figure class="plate">
<img src="../assets/ch05/labels.webp" alt="Left: the façade of Figure 1.2 in elevation, mostly grey with blue outlines around every window, along the string courses and the doorway, and aqua shrubs at its foot. Right: the survey from above, with grey paths and walls, blue lawns in the quadrangle and aqua hedges and trees along its edges." loading="lazy">
<figcaption><b>Figure 5.1.</b> The survey labelled by structure. Left, the façade of Figure 1.2 seen from the quadrangle (the survey points from 1 m in front of the wall to 3 m behind it). Right, a random 1.5 million of the 15.66 million points from above. Grey planar, blue edge, orange thin, aqua vegetated. Code: <code>labs/ch05/classify.py</code>, <code>figure.py</code>.</figcaption>
</figure>

## 5.1 Point clouds

A point cloud is an unordered array of positions, usually with something attached to each one. The survey file of Chapter 1, `tls.npz`, holds three things per point: a position as three `float32`, a colour as three `uint8`, and nothing else. The positions are stored relative to a site offset of (−129.44, −133.29, −14.27) m. Chapter 4 explains the reason: `float32` carries about seven significant digits, which is a tenth of a millimetre at 100 m from the origin but a centimetre at 100 km.

Other clouds carry more: intensity, return number, ring index, a timestamp per point, a normal. The LiDAR sweeps of Chapter 1 have a timestamp per return, and Chapter 4 needed it to place each return at its own pose. Whatever a pipeline drops at load time cannot be recovered later, so the course loaders keep every field and the analysis chooses.

**Density** is points per unit area of surface, not per unit volume, because almost every point lies on a surface. The survey was thinned to one point per 4 cm voxel in Chapter 1. A wall facing the scanner therefore holds at most about 625 points per m², and a wall seen obliquely holds fewer per m² of wall even though every voxel it crosses is filled. Raw terrestrial scans are far denser near each scanner position than far from it. A voxel grid caps that difference, which is one reason to thin a survey before using it as a reference.

A spinning LiDAR does the opposite. Its returns are spread evenly in angle, so the spacing on a surface grows in proportion to range and with the obliquity of the surface. Near the sensor the ground is covered densely, while a wall 30 m away gets a few rings. Any statistic pooled over returns is therefore weighted towards what was close. Chapter 1's 2.1 cm median already avoided this by keeping 2 to 10 m. Chapter 6 returns to it for this sensor.

## 5.2 Spatial data structures

Nearly every operation in this chapter starts with "the points near this one". Four structures answer that, and they trade exactness, memory and the cost of updates differently.

A **k-d tree** splits the points at the median of one coordinate, then splits each half on the next coordinate, and so on until the leaves hold a few points each. A query walks down to the leaf containing the query point and backtracks only into branches whose box could hold something closer than the best found so far. Building it costs $O(N \log N)$. A query is exact and costs about $O(\log N)$ for well-spread points. It suits a static cloud, and the survey is one. The course uses SciPy's `cKDTree`.

An **octree** divides space rather than points: a cube splits into eight children, recursively, wherever there are points. Its cells line up with fixed coordinates, which makes it natural for occupancy and for levels of detail. OctoMap is built on one, and PCL has an octree module.

A **hashed voxel grid** has no tree at all. Each point's voxel index $(\lfloor x/v \rfloor, \lfloor y/v \rfloor, \lfloor z/v \rfloor)$ becomes a key in a hash table. Lookup takes constant time, insertion too, and memory grows with the number of occupied voxels, not with the volume of the bounding box. Voxel downsampling (Section 5.5) is one pass over that table. It answers "which points share my voxel" directly, and "which points are within $r$" only approximately, by visiting the neighbouring voxels.

The **VDB tree** (Museth 2013) combines the last two. A hash map at the root points to a shallow tree of fixed fan-out, 32³ then 16³ children, whose leaves are dense 8³ blocks of voxels. Access to a neighbouring voxel is nearly always inside the same leaf, which makes it fast for the dense, local updates of TSDF fusion. The course meets it in Part E through VDBFusion (Chapter 19). In this chapter it is described from the paper only.

## 5.3 Nearest neighbours at scale

What does the tree buy on this survey? The geometry lab builds one over all 15.66 million points and queries 1,000 points perturbed by up to 10 cm from random survey points:

<!-- generated:knn-table -->
| Points in the tree | build | one nearest-neighbour query |
|---:|---:|---:|
| 100,000 | 0.0254 s | 0.93 µs |
| 1,000,000 | 0.447 s | 2.7 µs |
| 10,000,000 | 6.88 s | 3.9 µs |
| 15,658,781 (the whole survey) | 4.9 s | 3.7 µs |
| the same, brute force, no tree | none | 0.42 s |
<!-- /generated:knn-table -->

Brute force costs one pass over the whole array, 0.42 s per query. A nearest neighbour for every survey point would take 0.42 × 15.66 million seconds, about 76 days. With the tree it takes 5 s to build and about a minute of queries on one core. Between 100,000 and 15.66 million points the query time grows only from 1 to 4 µs.

Check G3 asked whether the tree is exact. For all 1,000 queries its distance equalled the brute-force minimum bit for bit.

Two cautions for later chapters. A $k$-nearest query and a radius query define different neighbourhoods: the first adapts to density and the second does not, so features computed from them behave differently where density changes. And the query tolerance `eps` in most libraries, including SciPy's, trades exactness for speed. The course leaves it at 0.

## 5.4 Local geometry

Take the $k$ nearest neighbours of a point, here $k = 32$ within 25 cm, and compute their covariance

$$C = \frac1n \sum_{i=1}^{n} (\mathbf p_i - \bar{\mathbf p})(\mathbf p_i - \bar{\mathbf p})^\top .$$

Its eigenvalues $\lambda_1 \ge \lambda_2 \ge \lambda_3 \ge 0$ are the variances of the neighbourhood along three orthogonal directions, and their square roots $s_1 \ge s_2 \ge s_3$ are standard deviations in metres. The eigenvector of $\lambda_3$ is the direction of least spread. On a surface that direction is the **normal**. Its sign is undefined, and a consistent orientation needs an extra rule, such as pointing towards the sensor that saw the point.

Three shapes give three patterns:

| Neighbourhood | $s_1, s_2, s_3$ | Example in the survey |
|---|---|---|
| a patch of plane | two large, one at the noise level | walls, paths, roofs |
| a piece of line or thin cylinder | one large, two small | railings, poles, cables |
| a scatter | all three comparable | foliage |

The literature turns this into normalised features (Demantké et al. 2011, Weinmann et al. 2015). Linearity is $(\lambda_1-\lambda_2)/\lambda_1$, planarity $(\lambda_2-\lambda_3)/\lambda_1$ and scattering $\lambda_3/\lambda_1$ (some papers use the square roots), and **surface variation** $\lambda_3/(\lambda_1+\lambda_2+\lambda_3)$ is the usual stand-in for curvature (Pauly et al. 2002). Those ratios have no units, which is convenient and also misleading. A flat wall with 5 mm of noise and a gentle 1 m-radius column can have the same planarity at one neighbourhood size.

`recon3d/geom.py` uses lengths instead, because the question asked of the labels is about lengths: does this point lie on something flat to within a few millimetres? Its rule, with thresholds `flat`, `thin` and `scatter`:

1. vegetated if $\lambda_3/\lambda_1 \ge$ `scatter`
2. planar if $s_3 <$ `flat`, overriding 1
3. thin if $s_2 <$ `thin` and $s_1 \ge 2.5\,s_2$, overriding both
4. edge otherwise
5. unlabelled if fewer than 10 neighbours, overriding everything

The order matters where conditions overlap, and the tests in `tests/test_ch05.py` pin it down on a plane, a wire, a ball of scattered points, a right-angled corner and a sparse line.

One of those tests shows how noisy the eigenvalues of only 32 points are. For points scattered uniformly in a ball, the true ratio $\lambda_3/\lambda_1$ is 1. With 32 neighbours its median is 0.53, and 13 % of the points fall below 0.4 and are labelled edge. A rule that thresholds a ratio of sample eigenvalues inherits that spread, and the survey's vegetated class is smaller than the foliage for this reason.

### What the thresholds were tuned on

The survey has no reference labels, so the three thresholds were chosen on synthetic scenes sampled the way the survey was: 2,500 points per m², 2 mm noise, then one point per 4 cm voxel. The training scene has two dihedral angles (90° and 120°), two cylinders (radius 1.5 and 4 cm), a wire and two balls of scattered points and small leaves. A grid search kept the combination with the best mean recall: `flat` = 4 mm, `thin` = 2 cm, `scatter` = 0.4. A test scene with other angles (100°, 135°), other radii (2.5 and 3 cm), other ball sizes and another seed was scored once, afterwards.

<!-- generated:confusion -->
**Training scene** (rows: true class; columns: label given)

| | planar | edge | thin | vegetated | recall |
|---|---:|---:|---:|---:|---:|
| planar | 19,583 | 0 | 0 | 0 | 1.000 |
| edge | 0 | 298 | 0 | 0 | 1.000 |
| thin | 0 | 257 | 272 | 1 | 0.513 |
| vegetated | 0 | 274 | 0 | 8,808 | 0.970 |

**Test scene** (rows: true class; columns: label given)

| | planar | edge | thin | vegetated | recall |
|---|---:|---:|---:|---:|---:|
| planar | 17,613 | 0 | 0 | 0 | 1.000 |
| edge | 0 | 254 | 0 | 0 | 1.000 |
| thin | 0 | 143 | 267 | 0 | 0.651 |
| vegetated | 0 | 428 | 0 | 11,610 | 0.964 |
<!-- /generated:confusion -->

Check T1 required a test recall of at least 0.85 for every class. Planar, edge and vegetated passed. **Thin failed, at 0.651**: the 3 cm cylinder was labelled edge.

The cause was found afterwards with two measurements on the same scenes. On a cylinder of radius $r$ sampled evenly around its circumference, the spread across it is $s_2 = r/\sqrt2$, so a 3 cm cylinder has $s_2 \approx 2.1$ cm. The measured median was 2.25 cm, above the 2 cm threshold. The training scene should have pushed the threshold higher, and it could not. Its 1.5 cm cylinder ($s_2$ = 1.1 cm) passed every candidate threshold. Its 4 cm cylinder failed every one of them for a different reason: 32 neighbours on a fat cylinder cover only a short length of it, so $s_1/s_2$ was 1.74, below the 2.5 the rule demands for something to count as long. All four values of `thin` from 2 to 5 cm scored the same on training, and the search kept the first.

With `thin` = 3 cm the test recall of thin would have been 1.0. That number comes from the test scene, though. Choosing the threshold now would be tuning on the test, and the test would stop measuring anything. The thresholds stay as chosen, T1 stays failed, and the honest description of the class is *cylinders up to about 2.5 cm in radius, and wires*.

## 5.5 Downsampling and outlier removal

Both are routinely applied to "remove noise". On a survey that is accurate to a few millimetres there is little noise to remove, and what each filter takes depends on the structure.

**Voxel downsampling** keeps one point per voxel of side $v$. Counting cells predicts what it keeps. A surface sampled every 4 cm keeps about $(4/v)^2$ of its points, and a line about $4/v$. The prediction was written down before the measurement:

<!-- generated:voxel-table -->
| Class | kept at 10 cm | predicted, by counting | kept at 20 cm | predicted |
|---|---:|---:|---:|---:|
| planar | 17.7 % | 16 % | 4.8 % | 4 % |
| edge | 21.2 % |  | 6.6 % |  |
| thin | 38.4 % | 40 % | 20.6 % | 20 % |
| vegetated | 18.3 % |  | 4.3 % |  |
| all | 20.0 % |  | 6.1 % |  |
<!-- /generated:voxel-table -->

The counting argument holds to within 2 percentage points. It also says the classes do not thin out evenly. At 20 cm a thin pole keeps a fifth of its points while a wall keeps a twentieth. After downsampling, a statistic pooled over points gives poles four times their former weight.

**Statistical outlier removal** (SOR) computes each point's mean distance to its 16 nearest neighbours and removes the points where that mean is more than 2 standard deviations above the global mean. **Radius outlier removal** (ROR) removes points with fewer than 8 neighbours within 10 cm. Both are in Open3D and PCL. Over the whole survey they remove 2.1 % and 6.1 % of the points, which sounds harmless.

<figure class="plate">
<!-- generated:fig5-2-chart -->
<svg class="chart" viewBox="0 0 640 298" role="img" aria-labelledby="f52t f52d">
<title id="f52t">Share of each structure class removed by two outlier filters</title>
<desc id="f52d">Horizontal bars, two per class. Statistical outlier removal takes 0.3 % of planar points, 2.4 % of edge, 47 % of thin and 1.6 % of vegetated. Radius outlier removal takes 2.1 %, 8.0 %, 64 % and 7.8 %. Values in the table below.</desc>
<line class="grid" x1="92.0" x2="92.0" y1="30" y2="264"/><text class="tick" x="92.0" y="280" text-anchor="middle">0 %</text>
<line class="grid" x1="231.4" x2="231.4" y1="30" y2="264"/><text class="tick" x="231.4" y="280" text-anchor="middle">20 %</text>
<line class="grid" x1="370.9" x2="370.9" y1="30" y2="264"/><text class="tick" x="370.9" y="280" text-anchor="middle">40 %</text>
<line class="grid" x1="510.3" x2="510.3" y1="30" y2="264"/><text class="tick" x="510.3" y="280" text-anchor="middle">60 %</text>
<rect class="bar s1" x="92" y="6" width="14" height="10"/><text class="lab" x="112" y="15">statistical (16 neighbours, mean + 2 sd)</text>
<rect class="bar s2" x="352" y="6" width="14" height="10"/><text class="lab" x="372" y="15">radius (fewer than 8 within 10 cm)</text>
<text class="lab" x="82" y="59.0" text-anchor="end">planar</text>
<rect class="bar s1" x="92" y="40" width="2.1" height="14"><title>planar, SOR: 0.30 %</title></rect><text class="tick" x="99.1" y="51">0.3 %</text>
<rect class="bar s2" x="92" y="57" width="14.6" height="14"><title>planar, ROR: 2.10 %</title></rect><text class="tick" x="111.6" y="68">2.1 %</text>
<text class="lab" x="82" y="105.0" text-anchor="end">edge</text>
<rect class="bar s1" x="92" y="86" width="16.6" height="14"><title>edge, SOR: 2.37 %</title></rect><text class="tick" x="113.6" y="97">2.4 %</text>
<rect class="bar s2" x="92" y="103" width="55.7" height="14"><title>edge, ROR: 7.98 %</title></rect><text class="tick" x="152.7" y="114">8 %</text>
<text class="lab" x="82" y="151.0" text-anchor="end">thin</text>
<rect class="bar s1" x="92" y="132" width="331.0" height="14"><title>thin, SOR: 47.47 %</title></rect><text class="tick" x="428.0" y="143">47 %</text>
<rect class="bar s2" x="92" y="149" width="447.7" height="14"><title>thin, ROR: 64.22 %</title></rect><text class="tick" x="544.7" y="160">64 %</text>
<text class="lab" x="82" y="197.0" text-anchor="end">vegetated</text>
<rect class="bar s1" x="92" y="178" width="10.8" height="14"><title>vegetated, SOR: 1.55 %</title></rect><text class="tick" x="107.8" y="189">1.6 %</text>
<rect class="bar s2" x="92" y="195" width="54.1" height="14"><title>vegetated, ROR: 7.77 %</title></rect><text class="tick" x="151.1" y="206">7.8 %</text>
<text class="lab" x="82" y="243.0" text-anchor="end">all</text>
<rect class="bar s1" x="92" y="224" width="14.3" height="14"><title>all, SOR: 2.05 %</title></rect><text class="tick" x="111.3" y="235">2.1 %</text>
<rect class="bar s2" x="92" y="241" width="42.5" height="14"><title>all, ROR: 6.09 %</title></rect><text class="tick" x="139.5" y="252">6.1 %</text>
</svg>
<!-- /generated:fig5-2-chart -->
<figcaption><b>Figure 5.2.</b> The share of each class removed by the two filters, from the 15.66 million labelled survey points. Code: <code>labs/ch05/geometry.py</code>, <code>chart.py</code>.</figcaption>
</figure>

<!-- generated:fig5-2-table -->
| Class | points | removed by SOR | removed by ROR |
|---|---:|---:|---:|
| planar | 6,453,799 | 0.30 % | 2.10 % |
| edge | 8,665,217 | 2.37 % | 7.98 % |
| thin | 18,444 | 47.47 % | 64.22 % |
| vegetated | 440,857 | 1.55 % | 7.77 % |
| all | 15,658,781 | 2.05 % | 6.09 % |
<!-- /generated:fig5-2-table -->

Removal is not even across classes. SOR removes 0.3 % of planar points and 47 % of thin ones, and ROR removes nearly two-thirds of the thin class. Neither filter measures noise. They measure how isolated a point is, and a railing is isolated by construction: a line sampled at 4 cm has 4 neighbours within 10 cm, where a plane has about 19. A map cleaned this way loses its railings and lamp posts first, and a reconstruction scored on the cleaned survey is never penalised for missing them.

The course does not filter the reference survey. Where a filter is applied to a reconstruction, its removal by class is reported next to it.

## 5.6 Surfaces

### Triangle meshes and their topology

A mesh is a vertex array and a triangle array of indices into it. Everything topological follows from which triangles share which edges. An edge used by one triangle is on a **boundary**. An edge used by two is interior, and an edge used by three or more is **non-manifold**, the kind that breaks many mesh algorithms. Triangles that share edges, directly or through a chain, form a **component**.

The façade mesh of Chapter 2 was made by Poisson reconstruction followed by trimming. The geometry lab counts its topology with union-find over shared edges:

<!-- generated:mesh-table -->
| Measure | Value |
|---|---:|
| vertices, triangles | 98,057, 173,761 |
| edges | 271,210 |
| boundary edges (one triangle) | 21,137 |
| non-manifold edges (three or more) | 0 |
| edge-connected components | 1,838 |
| triangles of zero area | 3,796 |
| median edge length | 5.04 cm |
| aspect ratio R / 2r, median and 99th percentile | 1.21, 30.5 |
| triangles with an angle under 10° | 8.6 % |
<!-- /generated:mesh-table -->

Check G2 required 1,838 components, the number Open3D's `cluster_connected_triangles` gives in Chapter 2's exercise 6, and union-find found 1,838. The mesh has no non-manifold edges, as Poisson output should not. One edge in thirteen lies on a boundary, which is what trimming does: it cuts the surface wherever the survey had no support, leaving holes at every window and fragments where vegetation was. Exercise 5 turns these counts into the number of holes.

The 3,796 triangles of zero area were a warning in the first run (a division by zero in the aspect ratio). They are counted and kept out of the shape statistics. Where they come from has not been traced. They matter for any code that divides by a triangle's area or normalises its normal.

### Point-to-triangle distance

Every geometric score in the course reduces to a distance from a point to a surface. For a mesh this is the distance to the nearest point of the nearest triangle. The nearest point on one triangle lies in one of seven regions: the face, one of three edges or one of three vertices. `geom.point_triangle` decides the region from six dot products, following Ericson (2005, Section 5.1.5), without a square root or a branch per point. The tests check it against hand-worked cases in all seven regions and against a dense sampling of the triangle.

Check G1 compared it with an independent implementation. For 2,000 points within 1 m of the façade mesh's bounding box, the brute-force minimum over all 173,761 triangles agreed with Open3D's `RaycastingScene.compute_distance` to within $5.5\times10^{-7}$ m. Open3D works in single precision, and a difference of half a micrometre at a median distance of 1.09 m is what single precision leaves. The brute force took 108 s. Open3D answers the same queries through a bounding-volume hierarchy instead, and Chapter 12 uses it.

### Mesh quality

The aspect ratio $R/2r$, circumradius over twice the inradius, is 1 for an equilateral triangle and grows without bound as a triangle flattens. The façade mesh has a median of 1.21. Its 99th percentile is 30, and 8.6 % of its triangles have an angle under 10°. Slivers like these do no harm to a distance computation. They do harm normals, curvature estimates and anything that solves a system on the mesh, such as a Laplacian. This mesh is used only for figures and distances.

## Lab: label the survey

`labs/ch05/classify.py` chooses the thresholds, scores them on the test scene (T1), labels the survey, and runs two checks that do not depend on the synthetic scenes.

**R1, flat cells.** Chapter 3 found 41 cells of 0.5 m on the façade whose survey points lie on a plane within 4 mm RMS. The lab rebuilds those cells from the survey with the same rule and takes the points more than 10 cm inside each cell's border. Of 2,825 such points, 99.4 % are labelled planar, against a required 90 %.

**R2, colour.** The labels never see colour. If the vegetated class really is foliage, its points should be greener. With the excess-green index $\text{ExG} = 2g - r - b$ on normalised colour, the median is 0.094 on vegetated points and 0.018 on planar ones. The required gap was 0.05, and the measured gap is 0.076.

Over the whole survey the shares are 41.2 % planar, 55.3 % edge, 2.8 % vegetated, 0.12 % thin and 0.5 % unlabelled.

That edge is the largest class needs explaining, and Figure 5.1 shows why. The lawns of the quadrangle are blue. Grass, gravel and worn stone are not flat to 4 mm over a 25 cm neighbourhood, and neither are mouldings, window reveals or rough masonry. Of the points labelled edge, 22 % have a normal within 25° of vertical (the planar class has 39 %), and their $s_3$ has a median of 13.8 mm, with a quarter of them under 7.9 mm. So in this course **edge means non-flat solid surface**: real edges and corners, plus every rough or curved surface between 4 mm and the scatter of foliage. The name is kept because it is the usual one. Read it as *rough or edged* when you see it in a later table.

What each label means here, then:

| Label | Means in this course | Share |
|---|---|---:|
| planar | flat to 4 mm (sd) over its 32 neighbours | 41.2 % |
| edge | everything solid that is not that: corners, mouldings, lawns, rough stone | 55.3 % |
| thin | wires and cylinders up to about 2.5 cm radius (T1 failed at 3 cm) | 0.12 % |
| vegetated | scattered in all three directions, $\lambda_3/\lambda_1 \ge 0.4$; foliage, not all of it | 2.8 % |
| unlabelled | fewer than 10 neighbours within 25 cm | 0.5 % |

## Run it yourself

The classification reads the 15.66 million survey points of Chapter 1's run and took 90 s on the course's compute server. The geometry lab took 9 minutes, most of them in two brute-force passes kept as references (G1 and G3). The smoke run labels only the survey within 15 m of the doorway, in under 10 s.

```bash
python -m pytest tests/test_ch05.py
python -W error -m labs.ch05.classify runs/ch01 runs/ch05/classify --smoke
python -W error -m labs.ch05.classify runs/ch01 runs/ch05/classify
python -W error -m labs.ch05.geometry runs/ch01 runs/ch05/classify/full/labels.npz runs/ch05/geometry
python -m labs.ch05.figure runs/ch05/classify/full runs/ch05/labels.webp
python labs/ch05/chart.py runs/ch05
```

`classify` ends with `"PASS": false`, which is the T1 failure above, and `geometry` with `"PASS": true`. The labels are in `results/ch05/classify/full/labels.npz`, one `uint8` per point of `tls.npz` in its order (0 unlabelled, 1 planar, 2 edge, 3 thin, 4 vegetated). Values to compare:

| File and key | Value |
|---|---|
| `classify/full/classify.json`, `shares.planar` | 0.41215 |
| `classify/full/classify.json`, `T1.recall.thin` | 0.65122 |
| `geometry/geometry.json`, `G1.max_abs_diff_m` | 5.486e-07 |
| `geometry/geometry.json`, `filters.thin.sor_removed` | 0.47473 |

## Exercises

1. **The spread across a cylinder.** Points are spread evenly around a circle of radius $r$. Show that the standard deviation along any diameter is $r/\sqrt2$. Which cylinder radius sits exactly on the 2 cm threshold?
   *Answer: $x = r\cos\theta$ with $\theta$ uniform has mean 0 and variance $r^2/2$. The radius on the threshold is $2\sqrt2 = 2.83$ cm*
2. **Why the fat cylinder is not long.** A 4 cm cylinder is sampled at one point per 4 cm voxel. Estimate how many points one ring holds, how long a stretch 32 neighbours cover, and from that $s_1$. Compare $s_1/s_2$ with 2.5.
   *Answer: a circumference of 25 cm holds about 6 points, so 32 neighbours span about 5 rings, or 20 cm. A uniform 20 cm stretch has $s_1 = 0.2/\sqrt{12} = 5.8$ cm, so $s_1/s_2 \approx 5.8/2.83 = 2.0$, below 2.5. The measured values were 5.2 cm and 1.74*
3. **Brute force at scale.** Using the k-NN table, how long would a nearest-neighbour query for every survey point take by brute force, and how long with the tree on one core?
   *Answer: $15.66\times10^6 \times 0.42$ s $= 6.6\times10^6$ s, about 76 days. With the tree, $15.66\times10^6 \times 3.8\ \mu$s $\approx 60$ s, plus 5 s to build*
4. **Seven regions.** For the triangle $(0,0,0)$, $(1,0,0)$, $(0,1,0)$, find the closest point to $(1, 1, 0)$, to $(2, -1, 0)$ and to $(0.25, 0.25, 2)$, and name each region.
   *Answer: $(0.5, 0.5, 0)$ on the edge between the last two vertices; $(1, 0, 0)$, a vertex; $(0.25, 0.25, 0)$, the face*
5. **Counting holes.** Compute the Euler characteristic $\chi = V - E + F$ of the façade mesh from the mesh table. A disc has $\chi = 1$, and each extra hole lowers it by one. If no component had a handle, how many holes would the mesh have?
   *Answer: $98{,}057 - 271{,}210 + 173{,}761 = 608$. With 1,838 components that are discs, $\chi$ would be 1,838, so there are about $1{,}838 - 608 = 1{,}230$ holes. The answer is approximate: the export also has vertices where two boundaries touch, and those break the disc-and-holes picture*
6. **What ROR sees.** Why does radius outlier removal with 8 neighbours within 10 cm remove most thin points? Count the neighbours of a point on a straight line and on a plane, both sampled every 4 cm.
   *Answer: on the line 4 (at 4 and 8 cm on either side), below 8. On the plane about $\pi \times 10^2/4^2 - 1 \approx 19$*
7. **Do not fix T1 this way.** A colleague proposes setting `thin` = 3 cm because the test recall then becomes 1.0. What is wrong, and what would be a legitimate fix?
   *Answer: the value is chosen on the test scene, so the test no longer tests it. A legitimate fix changes the training scene so that the threshold is constrained there, for example with cylinders of 2 to 3.5 cm radius, and then scores a new, unseen test scene*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Bentley, J. L. (1975). Multidimensional binary search trees used for associative searching. *Communications of the ACM* 18(9), 509–517. The k-d tree; SciPy's implementation is used. [R]
- Museth, K. (2013). VDB: High-resolution sparse volumes with dynamic topology. *ACM Transactions on Graphics* 32(3), 27. [P]
- Pauly, M., Gross, M. and Kobbelt, L. P. (2002). Efficient simplification of point-sampled surfaces. *IEEE Visualization*, 163–170. Surface variation. [P]
- Demantké, J., Mallet, C., David, N. and Vallet, B. (2011). Dimensionality based scale selection in 3D lidar point clouds. *ISPRS Archives* XXXVIII-5/W12, 97–102. [P]
- Weinmann, M., Jutzi, B., Hinz, S. and Mallet, C. (2015). Semantic point cloud interpretation based on optimal neighborhoods, relevant features and efficient classifiers. *ISPRS Journal of Photogrammetry and Remote Sensing* 105, 286–304. [P]
- Rusu, R. B., Marton, Z. C., Blodow, N., Dolha, M. and Beetz, M. (2008). Towards 3D point cloud based object maps for household environments. *Robotics and Autonomous Systems* 56(11), 927–941. Statistical outlier removal. [I]
- Ericson, C. (2005). *Real-Time Collision Detection*. Morgan Kaufmann. Closest point on a triangle, Section 5.1.5. [I]
- Woebbecke, D. M., Meyer, G. E., Von Bargen, K. and Mortensen, D. A. (1995). Color indices for weed identification under various soil, residue, and lighting conditions. *Transactions of the ASAE* 38(1), 259–269. The excess-green index. [I]

## State of this chapter

| Item | Status |
|---|---|
| 5.1 point clouds | written; sampling bias with range is measured in Chapter 6, not here |
| 5.2 spatial data structures | written; k-d tree used and checked (G3); octree and hashed grid described; VDB from the paper only |
| 5.3 nearest neighbours | measured on the full survey |
| 5.4 local geometry | written, `recon3d/geom.py` with tests; **T1 fails** (thin recall 0.651), cause measured, thresholds not retuned |
| 5.5 downsampling and outliers | measured by class; the voxel prediction holds to 2 points |
| 5.6 surfaces | written, G1 and G2 pass; 3,796 zero-area triangles reported |
| Lab, survey labels | R1 and R2 pass; labels published; the edge class is broad, as described above |
| Exercises | answers checked by hand or read from the runs |
| Re-run from a clean clone of commit `4fae246` | `classify` outputs and the labels byte-identical; `geometry` identical except its timings; 40 tests pass |
