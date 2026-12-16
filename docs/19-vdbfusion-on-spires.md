# 19. VDBFusion on Spires

Chapter 18 wrote truncated signed distance fusion from its equations and found that the fused mesh traded 0.063 of recall for 0.040 of precision against the 5 cm voxel means. This chapter runs the published implementation of the same method, VDBFusion (Vizzo et al., 2022), on the same walk, with settings chosen by a stated rule rather than by its score. It asks three things. How does the library's mesh compare with the voxel means and with Chapter 18's, what do the dual returns of the sensor do to it, and where does it fail.

## 19.1 Configuration by a stated rule

A method's settings can be chosen to look good on the data it is scored on, and nothing in a score shows that this happened. The settings here are therefore taken from one place, fixed before the first scored run, and changed only where the course's data require it. That place is the example configuration that VDBFusion's repository gives for the Newer College dataset, a handheld lidar walk through Oxford college buildings like this one (`examples/python/config/newer_college.yaml`): voxels of 10 cm, a truncation of three voxels, no space carving, unit weights, holes filled when the mesh is extracted, and a minimum weight of 10 before a voxel is meshed. Two things change. Its ranges of 1 to 200 m become the course's 1 to 60 m, the ranges every chapter since Chapter 14 has used. And the walk is fused at 5 cm as well as 10 cm, since 5 cm is the voxel of the control and of Chapter 18. The truncation stays three voxels at both sizes.

The library is used as published, version 0.1.6 from PyPI, which needs Python 3.10 and runs in its own environment. Every return is placed with the pose at its own time (Chapter 14) and integrated with the sensor's position at that time as the ray's origin. VDBFusion takes one origin per call, so the returns are grouped by timestamp and each group is one call.

Tuned settings are not reported. Tuning them on this walk would mean scoring candidate settings against the Keble survey, and no tuning step of the course may read the survey. The other Spires sites have their own sequences and surveys, and tuning on one of them and scoring once here would be a fair test, but the course does not do it.

One more mesh is made to connect this chapter with the last: 5 cm, minimum weight 0 and no hole filling. It is Chapter 18's straight-line fusion of the same returns, run by the library.

## 19.2 Input variants

The sensor reports two returns per beam, and in about 96 % of pairs the two are the same point (Chapter 11). Chapters 16 to 18 removed one copy of each identical pair. Here the export keeps all of them, flags the copy that Chapters 16 to 18 removed and flags the later-stamped echo of every pair, which Chapter 11 found to be the farther one whenever the two differ. Three inputs are cut from one export:

| Input | returns |
|---|---:|
| every return | 388,725,917 |
| duplicates removed, the input of Chapters 16 to 18 | 202,706,152 |
| first return only | 194,214,405 |

Every return gives most surfaces two identical updates per beam, which a running average with unit weights cannot tell from two beams. It doubles the weights, so more voxels pass the minimum weight of 10, and it leaves the mean unchanged. First return only also drops the farther echo of each pair that differs, 8.5 million returns.

## 19.3 Results at 5 and 10 cm, by structure class

All eight maps are scored with Chapter 16's `score()` against the 5 cm voxel means of the same returns: precision is the share of mesh samples, one per 4 cm², within 5 cm of the survey, and recall the share of survey points within 15 m of the path that have a sample within 5 cm. Differences come from the paired block bootstrap over 10 m squares. From Chapter 18's records, computed before this lab was written, the minimum detectable effects were about 0.024 in precision and 0.014 in recall against the control, and about 0.0004 and 0.0003 between two fusions of the same returns.

<figure>
<img src="../assets/ch19/vdb.webp#only-light" alt="Two panels. Left, for each of seven VDBFusion meshes, its precision and recall minus those of the 5 cm voxel means: precision gains from +0.06 to +0.30 and recall losses from −0.06 to −0.15, all with narrow intervals. Right, recall by structure class: planar and edge surfaces keep most of their recall, vegetation falls from 0.83 to between 0.31 and 0.46, and thin structures from 0.58 to between 0.20 and 0.44.">
<img src="../assets/ch19/vdb-dark.webp#only-dark" alt="Two panels. Left, for each of seven VDBFusion meshes, its precision and recall minus those of the 5 cm voxel means: precision gains from +0.06 to +0.30 and recall losses from −0.06 to −0.15, all with narrow intervals. Right, recall by structure class: planar and edge surfaces keep most of their recall, vegetation falls from 0.83 to between 0.31 and 0.46, and thin structures from 0.58 to between 0.20 and 0.44.">
<figcaption><b>Figure 19.1.</b> Left, precision and recall at 5 cm of each VDBFusion mesh minus Chapter 16's 5 cm voxel means, with 95 % intervals from the paired block bootstrap. Right, recall at 5 cm by Chapter 5's structure class for the control and three of the meshes.</figcaption>
</figure>

<!-- generated:vdb-table -->
| Map | triangles | samples | precision at 5 cm | recall at 5 cm | precision − control (se) | recall − control (se) |
|---|---:|---:|---:|---:|---:|---:|
| 5 cm voxel means (control) | | 23,715,980 | 0.5531 | 0.9045 | | |
| 5 cm, every return | 17,755,784 | 41,500,598 | 0.8071 | 0.8018 | +0.2540 (0.0068) | -0.1028 (0.0070) |
| 5 cm, duplicates removed | 15,450,710 | 36,630,631 | 0.8376 | 0.7702 | +0.2845 (0.0079) | -0.1343 (0.0096) |
| 5 cm, first return only | 14,650,497 | 34,920,675 | 0.8526 | 0.7580 | +0.2995 (0.0084) | -0.1465 (0.0111) |
| 10 cm, every return | 5,411,182 | 51,443,408 | 0.6847 | 0.7910 | +0.1317 (0.0093) | -0.1135 (0.0075) |
| 10 cm, duplicates removed | 5,070,608 | 48,540,940 | 0.7063 | 0.7835 | +0.1533 (0.0091) | -0.1210 (0.0075) |
| 10 cm, first return only | 4,581,897 | 44,139,915 | 0.7523 | 0.7731 | +0.1992 (0.0094) | -0.1314 (0.0083) |
| 5 cm, duplicates removed, minimum weight 0, no hole filling | 29,489,276 | 65,051,140 | 0.6133 | 0.8399 | +0.0602 (0.0085) | -0.0647 (0.0048) |
<!-- /generated:vdb-table -->

Every mesh is more precise than the voxel means and recalls less of the survey, and every difference is several times its minimum detectable effect. With the stated settings and duplicates removed, the 5 cm mesh gains 0.285 in precision and loses 0.134 in recall. The minimum weight does most of this. Against the mesh with minimum weight 0 and no hole filling, the stated settings gain 0.224 in precision and lose 0.070 in recall. That mesh in turn scores 0.613 and 0.840, close to Chapter 18's 0.593 and 0.842. Those two come from different samples and are not a paired test. The library meshes a cube only if all eight of its voxels were updated, where Chapter 18 required both voxels of every edge the surface crosses (19.5), so the two are not the same mesh.

For comparison, Chapter 17's filter that removes the points with the fewest returns reached precision 0.751 at recall 0.842, against the same control. The stated settings at 5 cm reach 0.838 at 0.770. Neither dominates the other, and the minimum weight is itself a filter on the number of returns, applied to voxels.

<!-- generated:pairs-table -->
| Comparison | precision difference (se) | recall difference (se) |
|---|---:|---:|
| 5 cm: every return − duplicates removed | -0.0305 (0.0027) | +0.0316 (0.0050) |
| 5 cm: first return only − duplicates removed | +0.0150 (0.0022) | -0.0121 (0.0028) |
| 10 cm: every return − duplicates removed | -0.0216 (0.0022) | +0.0075 (0.0010) |
| 10 cm: first return only − duplicates removed | +0.0459 (0.0046) | -0.0104 (0.0015) |
| duplicates removed: 10 cm − 5 cm | -0.1312 (0.0103) | +0.0133 (0.0083) |
| 5 cm, duplicates removed: stated rule − weight 0 without hole filling | +0.2243 (0.0113) | -0.0697 (0.0090) |
<!-- /generated:pairs-table -->

The inputs behave as 19.2 expected. Keeping every return lowers precision and raises recall, because doubled weights let more voxels pass the minimum weight, including those of rarely seen clutter. First return only does the opposite: it raises precision by 0.015 at 5 cm and 0.046 at 10 cm, and loses about 0.01 of recall at both. All four differences are resolved by the bootstrap. Going from 5 to 10 cm costs 0.131 in precision, and the gain of 0.013 in recall is within the bootstrap's noise.

<!-- generated:class-table -->
| Map | planar (5,462,269) | edge (7,106,359) | vegetated (406,774) | thin (14,057) |
|---|---:|---:|---:|---:|
| 5 cm voxel means (control) | 0.871 | 0.865 | 0.828 | 0.584 |
| 5 cm, every return | 0.805 (-0.066) | 0.688 (-0.177) | 0.420 (-0.408) | 0.246 (-0.338) |
| 5 cm, duplicates removed | 0.766 (-0.105) | 0.649 (-0.216) | 0.404 (-0.424) | 0.201 (-0.383) |
| 5 cm, first return only | 0.753 (-0.117) | 0.628 (-0.236) | 0.390 (-0.438) | 0.180 (-0.404) |
| 10 cm, every return | 0.836 (-0.034) | 0.660 (-0.204) | 0.317 (-0.511) | 0.345 (-0.238) |
| 10 cm, duplicates removed | 0.826 (-0.044) | 0.652 (-0.213) | 0.313 (-0.516) | 0.322 (-0.262) |
| 10 cm, first return only | 0.812 (-0.058) | 0.635 (-0.229) | 0.302 (-0.526) | 0.280 (-0.304) |
| 5 cm, duplicates removed, minimum weight 0, no hole filling | 0.858 (-0.013) | 0.749 (-0.115) | 0.459 (-0.369) | 0.435 (-0.149) |
<!-- /generated:class-table -->

The losses are not spread evenly. On planar surfaces the 10 cm mesh with duplicates removed recalls 0.826 against the control's 0.871, while on vegetation every setting recalls less than half of what the control does, and on thin structures such as railings and posts, at most three quarters. Without the minimum weight and hole filling, recall of vegetation rises only from 0.404 to 0.459, so the threshold explains little of the loss. A likely reason, not tested here, is that leaves and thin bars are hit in a different place by each beam, so the average of their signed distances changes sign in few voxels.

## 19.4 Runtime and memory per sweep

<!-- generated:runtime-table -->
| Setting | returns per sweep (median) | seconds per sweep: median | 95th percentile | largest | integration (min) | extraction (s) | peak memory (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 cm, every return | 56,186 | 0.300 | 0.344 | 0.497 | 34.8 | 12.0 | 3.55 |
| 5 cm, duplicates removed | 29,060 | 0.161 | 0.206 | 0.281 | 19.8 | 10.7 | 3.30 |
| 5 cm, first return only | 28,068 | 0.149 | 0.174 | 0.209 | 18.0 | 9.7 | 3.08 |
| 10 cm, every return | 56,186 | 0.282 | 0.331 | 0.374 | 33.0 | 4.7 | 1.14 |
| 10 cm, duplicates removed | 29,060 | 0.151 | 0.188 | 0.236 | 17.9 | 3.4 | 1.03 |
| 10 cm, first return only | 28,068 | 0.141 | 0.166 | 0.196 | 16.8 | 2.9 | 0.95 |
| 5 cm, duplicates removed, minimum weight 0, no hole filling | 29,060 | 0.152 | 0.188 | 0.220 | 18.0 | 24.0 | 4.77 |
<!-- /generated:runtime-table -->

The sensor turns at 10 Hz, so a sweep arrives every 0.1 s, and no setting keeps up: the median sweep takes 0.15 to 0.30 s. The cost follows the number of calls more than the voxel size. Nearly every return of this sensor carries its own timestamp, so the 202.7 million returns with duplicates removed need 198.7 million calls, one per group, each with a handful of points. Integrating each sweep from one origin would need one call where this needs about 29,000, and would start each ray up to 0.1 s of walking away from where it was measured. The lab keeps the correct origins and reports the cost. Memory is small: the 5 cm volume of the whole walk peaked at 3.3 GB with duplicates removed, the 10 cm one at 1.0 GB. The figures are per process, measured inside the integration with two settings running at once on the course's compute server.

<figure>
<img src="../assets/ch19/grow.webp" alt="An animation of the 10 cm VDBFusion mesh growing over the walk, seen from the south-west, coloured from light blue where it lies on the survey to dark blue where it is 25 cm or more away, with the path walked so far drawn in red.">
<figcaption><b>Figure 19.2.</b> The map growing over the walk: the 10 cm mesh with duplicates removed, extracted every 171 sweeps, about every 17 s of the walk, and coloured by each vertex's distance to the survey. Grey vertices lie outside the survey's box. The red line is the path walked so far.</figcaption>
</figure>

## 19.5 A catalogue of failures

<figure>
<img src="../assets/ch19/errmesh.webp#only-light" alt="The 5 cm VDBFusion mesh of the whole walk seen from the south-west, coloured from light blue where it lies on the survey to dark blue where it is 25 cm or more away.">
<img src="../assets/ch19/errmesh-dark.webp#only-dark" alt="The 5 cm VDBFusion mesh of the whole walk seen from the south-west, coloured from light blue where it lies on the survey to dark blue where it is 25 cm or more away.">
<figcaption><b>Figure 19.3.</b> The 5 cm mesh with duplicates removed and the stated settings, each vertex coloured by its distance to the survey. Grey vertices lie outside the survey's box, where no score is computed.</figcaption>
</figure>

`labs/ch19/errmesh.py` redraws the samples that were scored, rebuilds the control, and counts two kinds of failure of the 5 cm mesh with duplicates removed and the stated settings in 5 m cells. A precision failure is a mesh sample with no survey point within 5 cm. A survey point within 15 m of the path is lost by the fusion when a control sample lies within 5 cm of it and no mesh sample does. The four cells with the most failures of each kind, at least 20 m apart, form the catalogue. Locations are in metres east and north of the start of the walk. Each image is drawn from the nearest point of the path and covers 16 m around the cell, which lies at its centre. The mesh is coloured as in Figure 19.3, and in the recall images the survey points lost by the fusion are orange.

The ranking was changed once, after the first full run. That run ranked every survey point the mesh missed, and its cells were roofs and a tree canopy that the control misses as well, places the sensor did not see rather than failures of the fusion. The first ranking is kept in the records as `recall_fail_raw`.

| # | kind | east, north (m) | failures in the cell | mesh precision, recall in the cell | control precision, recall in the cell |
|---|---|---|---:|---|---|
| 1 | precision | 38.5, −9.8 | 132,553 samples | 0.654, 0.747 | 0.426, 0.931 |
| 2 | precision | 73.5, 20.2 | 126,019 samples | 0.157, 0.169 | 0.156, 0.527 |
| 3 | precision | 18.5, −9.8 | 113,541 samples | 0.459, 0.765 | 0.332, 0.983 |
| 4 | precision | 43.5, 25.2 | 82,465 samples | 0.541, 0.751 | 0.326, 0.932 |
| 5 | recall | 13.5, −29.8 | 228,366 survey points | 0.937, 0.134 | 0.709, 0.474 |
| 6 | recall | −61.5, −29.8 | 131,456 survey points | 0.906, 0.730 | 0.607, 0.952 |
| 7 | recall | 8.5, −54.8 | 121,721 survey points | 0.797, 0.599 | 0.587, 0.879 |
| 8 | recall | 8.5, 0.2 | 97,112 survey points | 0.826, 0.742 | 0.546, 0.916 |

In all four precision cells the mesh is at least as precise as the control. These are not places where the fusion adds error. They are places where the sensor saw surfaces that the survey does not hold, and every map built from the walk is penalised there. Cell 2 is a large tree: in its image the canopy above and the ground under it are dark, more than 25 cm from any survey point, and both maps score about 0.16. Cells 1, 3 and 4 are facades with shrubs and small trees in front of them, whose foliage shows dark in the images. That the survey lacks these surfaces is read from the images and the cell scores; it is not tested further here.

The recall cells are different: there the control recalls what the mesh loses. In cell 5, the gable and the bay window above an archway, the mesh recalls 0.134 of the survey and the control 0.474. In cells 6 to 8 the lost points lie mostly on the upper parts of tall facades, gables and towers, and on shrubs. Seen from the walk, those surfaces are far and steep, and few beams reach each voxel, so the minimum weight of 10 is the likely cause. Against the mesh with minimum weight 0, recall rises by 0.070 over the whole walk (19.3), but this lab does not measure where.

<p>
<img src="../assets/ch19/fail-1.webp" width="49%" alt="Failure 1, precision: a facade with a tower and a shrub in front, the mesh mostly light blue, the shrub darker.">
<img src="../assets/ch19/fail-2.webp" width="49%" alt="Failure 2, precision: a large tree, its canopy and the ground under it dark blue, far from any survey point.">
<img src="../assets/ch19/fail-3.webp" width="49%" alt="Failure 3, precision: a facade with small trees in front, the trees dark blue.">
<img src="../assets/ch19/fail-4.webp" width="49%" alt="Failure 4, precision: a tall facade beside the bare branches of a tree, the branches dark blue.">
<img src="../assets/ch19/fail-5.webp" width="49%" alt="Failure 5, recall: a gable with a bay window above an archway; the upper gable, the window and the archway are orange, lost by the mesh.">
<img src="../assets/ch19/fail-6.webp" width="49%" alt="Failure 6, recall: the upper half of a tall facade with large windows is orange, lost by the mesh; its lower half and a shrub are kept.">
<img src="../assets/ch19/fail-7.webp" width="49%" alt="Failure 7, recall: a four-storey facade with a tower behind it; orange patches on the tower, the roof line and a shrub.">
<img src="../assets/ch19/fail-8.webp" width="49%" alt="Failure 8, recall: a gable end with a bell turret; orange along the roof edge, the turret and the shrubs at its foot.">
</p>

<p><b>Figures 19.4 to 19.11.</b> The eight catalogued cells, in the order of the table, each drawn from the nearest point of the path.</p>

## The lab

`labs/ch19/vdb.py` runs the whole comparison. `export.py` writes the returns of the walk once, with their origins and flags, `integrate.py` runs VDBFusion in its own environment for each setting, and `vdb.py` samples and scores each mesh with Chapter 16's functions and computes the recall of each structure class as Chapter 17 did. The checks, written before the first scored run:

- V1, a known answer: Chapter 2's sphere of radius 1 m, seen from twelve positions 4 m away with 40,000 exact rays each, through VDBFusion at 5 cm. The median radial error of the mesh vertices is at most 5 mm, with minimum weight 0 and with 10
- V2, a known answer from a second implementation: the noise-free plane of Chapter 18. The straight-line distance puts the mesh behind the plane, and Chapter 18's code gave 2.715 mm for it. VDBFusion's median signed error is within 1 mm of that
- A1, accounting: duplicates removed is 202,706,152 returns on the full run, the count of Chapters 16 to 18, and every setting integrated exactly the returns of its input
- A2, accounting: every triangle of every mesh is assigned to exactly one 25 m square and sampled there
- R1, reproduction: the control's precision and recall equal Chapter 16's records to 10⁻¹²

The first smoke run passed every check, and showed two things the checks did not ask about. On the sphere with minimum weight 0 the median error was 4.1 mm but the mean −48.7 mm. With holes filled, the 99th percentile of the error was 164 mm; without, 7.6 mm, and the median of 2.47 mm and mean of 2.38 mm then matched Chapter 18's 2.45 and 2.36. Hole filling meshes cubes that hold voxels no ray reached. The extra mesh of 19.1 was therefore changed from holes filled to holes not filled before the full run, as Chapter 18 meshed. The stated settings were not changed, and no check changed.

The second thing was a prediction written in the lab before the smoke run: that the extra mesh would reproduce Chapter 18's smoke mesh, about 1.10 million triangles. It had 816,832. `diag_mesh.py` tested why. On the sphere the library and Chapter 18 give the same 7,650 vertices. On the smoke sweeps, Chapter 18's own fusion meshed under the rule that all eight voxels of a cube must be updated gives 819,861 triangles, against 1,099,588 under its edge rule, which closes 99 % of the gap. The difference is the meshing rule, not the fusion. VDBFusion also evaluates each voxel at its centre, $(i + \tfrac12)v$, while OpenVDB's ray traversal steps through cells centred at $iv$, so the voxels a ray updates are offset by half a voxel from the ones it passes through. The lab records this and does not test what it costs.

The first full run stopped in the export with a corrupt read of the sweep archive. The export's worker processes were forked from a parent that had the archive open and shared its file handle. `diag_race.py` reads the same 80 sweeps three ways: serially, with workers sharing the parent's handle, and with each worker opening the archive itself. With the shared handle, 71 of 80 reads failed, 69 on a second run and 59 in the clean-clone run. With a handle per worker, none failed. The export now opens the archive in each worker, the smoke run was repeated, and the full run was started again.

V1, V2, A1, A2 and R1 pass on the smoke and the full run, with no warnings.

`errmesh.py` and `grow.py` have checks of their own, written before their first runs. E1: the precision and recall recomputed from the redrawn samples equal the lab's to 10⁻¹². E2: for 50 random samples, the distance to the nearest survey point by brute force equals the k-d tree's to 10⁻⁹ m. E3, added with the control: the rebuilt control's scores equal the lab's to 10⁻¹². G1: the last frame of the growing map has as many triangles as the lab's 10 cm mesh with duplicates removed, 5,070,608. G2: there are as many frames as the extraction interval implies, 40. E3 failed on its first smoke and full run, in the seventh decimal. The lab stores the control's samples as 32-bit floats before scoring, and the catalogue had kept them as 64-bit. Rounded the same way, the smoke run matched in every digit, and so did the full run. All five pass, with no warnings. The export's 202,706,152 returns with duplicates removed are the count of Chapters 16 to 18.

## Run it yourself

```bash
VDB_PYTHON=<python 3.10 with vdbfusion 0.1.6> SPIRES_ROOT=<dataset root> python -W error -m labs.ch19.vdb runs/ch19/vdb runs/ch01 runs/ch05/classify/full --smoke
VDB_PYTHON=<python 3.10 with vdbfusion 0.1.6> SPIRES_ROOT=<dataset root> python -W error -m labs.ch19.vdb runs/ch19/vdb runs/ch01 runs/ch05/classify/full
SPIRES_ROOT=<dataset root> python -W error -m labs.ch19.errmesh runs docs/assets/ch19
VDB_PYTHON=<python 3.10 with vdbfusion 0.1.6> SPIRES_ROOT=<dataset root> python -W error -m labs.ch19.grow runs docs/assets/ch19
VDB_PYTHON=<python 3.10 with vdbfusion 0.1.6> SPIRES_ROOT=<dataset root> python -W error -m labs.ch19.diag_mesh runs/ch19/diag_mesh
python -W error -m labs.ch19.diag_race
python labs/ch19/chart.py runs
```

VDBFusion 0.1.6 is installed with `pip install vdbfusion==0.1.6` into a Python 3.10 environment of its own. The lab needs Chapter 1's 4 cm survey and Chapter 5's labels. The published full run took 116 minutes on the course's compute server, two settings at a time, and peaked at 11.3 GB in the main process and 5.1 GB in the largest VDBFusion process. The catalogue took 9 minutes and the growing map 24. The records of the published run are in `results/ch19/`. Values to compare:

| File and key | Value |
|---|---|
| `vdb/full/vdb.json`, `export.every` | 388725917 |
| `vdb/full/vdb.json`, `runtime.vdb5_dedup.triangles` | 15450710 |
| `vdb/full/vdb.json`, `scores.vdb5_dedup.precision` | 0.837588 |
| `vdb/full/vdb.json`, `scores.vdb10_dedup.recall` | 0.783471 |
| `vdb/full/vdb.json`, `known.plane_w0.median_mm` | -2.710015 |

## Exercises

1. With every return, most surfaces receive two identical updates per beam. What does that do to the stored distance of a voxel and to its weight, and why does it change the mesh at all?
   *Answer: the mean is unchanged and the weight doubles. The mesh changes because the minimum weight of 10 is reached by voxels seen by five beams instead of ten*
2. The median sweep with duplicates removed at 5 cm takes 0.161 s and the sensor turns at 10 Hz. How long would the 6,825 sweeps take at that rate, against the walk's own length?
   *Answer: $6825 \times 0.161 = 1{,}099$ s, about 18 min, against the 681 s of the walk*
3. At 10 cm, how far from the true surface can a vertex lie through the voxel size alone if the surface is placed by linear interpolation between voxel centres and the true surface is curved with radius 1 m?
   *Answer: the sagitta of a 10 cm chord on a 1 m radius, $1 - \sqrt{1 - 0.05^2} = 1.25$ mm, small against the 5 cm tolerance*
4. The paired standard error of first return only minus duplicates removed at 5 cm is 0.0022 in precision. What is the smallest difference this comparison detects?
   *Answer: $2.8 \times 0.0022 = 0.0062$*
5. Vegetation keeps less than half its recall even without the minimum weight. Which change to the fusion would you try first, and what would it cost on the facades?
   *Expected answer, not measured: a weight that falls with the spread of the distances a voxel receives, or a separate layer for surfaces that never settle. Either changes the mean on stable surfaces only where they are seen at grazing angles, which costs recall on facades seen obliquely*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Vizzo, I., Guadagnino, T., Behley, J. and Stachniss, C. (2022). VDBFusion: flexible and efficient TSDF integration of range sensor data. *Sensors* 22(3), 1296. doi:10.3390/s22031296. The library, version 0.1.6, and the Newer College configuration of its repository. [R]
- Curless, B. and Levoy, M. (1996). A volumetric method for building complex models from range images. *SIGGRAPH*. The running average with unit weights. [P]
- Museth, K. (2013). VDB: high-resolution sparse volumes with dynamic topology. *ACM Transactions on Graphics* 32(3), article 27. doi:10.1145/2487228.2487235. The data structure under the library. [P]
- Ramezani, M., Wang, Y., Camurri, M., Wisth, D., Mattamala, M. and Fallon, M. (2020). The Newer College dataset: handheld LiDAR, inertial and vision with ground truth. *IROS*. The dataset whose configuration supplies the stated settings. [P]

## State of this chapter

| Item | Status |
|---|---|
| 19.1 | stated-rule settings run at 5 and 10 cm. Tuned settings not reported: tuning on this walk would read its survey |
| 19.2–19.4 | scored on the full walk |
| 19.5 | catalogue of eight cells with images; the ranking of recall failures was changed once after the first full run |
| Lab | V1, V2, A1, A2 and R1 pass on the smoke and the full run. The prediction about the extra mesh failed, and `diag_mesh.py` found the meshing rule as the cause. The first full run stopped on a shared file handle, found by `diag_race.py` and fixed |
| Figures | Figure 19.1, light and dark. Figure 19.2, animated. Figure 19.3, light and dark, and one image per catalogued cell |
| Exercises | answers 1–4 checked by hand, 5 marked as expected |
| Re-run from a clean clone of commit `305a34b` | smoke and full scores, pairs, class recalls, the catalogue and the growing map identical in every digit to the first run, and the 5 cm mesh byte for byte. Only timings and memory peaks differ: the full lab took 121 minutes against 116. V1, V2, A1, A2, R1, E1, E2, E3, G1 and G2 pass. `diag_mesh.py` gives the same counts and `diag_race.py` fails 59 of 80 shared-handle reads and none with a handle per worker. 74 tests pass |
