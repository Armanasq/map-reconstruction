---
hide: [navigation, toc]
title: Home
---

<div class="title-page" markdown>

<div class="overline">A course built on the Oxford Spires dataset</div>

# 3D Map Reconstruction from Real Sensor Data

<p class="standfirst">How a handheld LiDAR, three cameras and an inertial sensor become a map of an Oxford college, and how to tell whether that map is right.</p>

The course works through one recording at a time. Each method is derived, implemented and run on the raw data, then scored against a terrestrial laser survey that locates the same walls to a few millimetres. It assumes undergraduate linear algebra and probability and working Python. Nothing about 3D reconstruction is assumed.

<div class="begin" markdown>
[Begin with Chapter 1](01-what-3d-map-reconstruction-is.md) [Setup](setup.md) [Full outline](toc.md)
</div>

</div>

## Contents

<ul class="contents">
<li><span class="part">A</span><span class="name">Foundations</span><span class="chapters">1–5</span></li>
<li><span class="part">B</span><span class="name">Sensors and the dataset</span><span class="chapters">6–11</span></li>
<li><span class="part">C</span><span class="name">Measuring a reconstruction</span><span class="chapters">12–13</span></li>
<li><span class="part">D</span><span class="name">A first map from reference poses</span><span class="chapters">14–15</span></li>
<li><span class="part">E</span><span class="name">Surface reconstruction and volumetric fusion</span><span class="chapters">16–20</span></li>
<li><span class="part">F</span><span class="name">Forward-model LiDAR fusion</span><span class="chapters">21–26</span></li>
<li><span class="part">G</span><span class="name">Estimating the trajectory</span><span class="chapters">27–31</span></li>
<li><span class="part">H</span><span class="name">Reconstruction from images</span><span class="chapters">32–36</span></li>
<li><span class="part">I</span><span class="name">Multi-sensor, site-scale mapping</span><span class="chapters">37–40</span></li>
<li><span class="part">J</span><span class="name">Research practice</span><span class="chapters">41–42</span></li>
</ul>

Parts A to F form the core: a complete LiDAR reconstruction of one sequence under the dataset's reference trajectory. Part G removes that trajectory. Parts H to J extend to images, several sensors and a whole site.

## How results are marked

<dl class="marks">
<dt>[I]</dt><dd>Implemented in this course and run on the course data.</dd>
<dt>[R]</dt><dd>Published code, re-run here under the course protocol.</dd>
<dt>[P]</dt><dd>Discussed from the paper. The numbers are the authors'.</dd>
</dl>

A chapter is published when its acceptance tests pass. A test that fails stays in the text, with the measured cause.

## State of the work

Chapter 1 is written, with its three figures. One figure fails an acceptance test, and the chapter shows why.

[Chapter 2](02-tools-and-environment.md) is written except for the part that builds VDBFusion from source, which has not been run. Its lab fails one of its own acceptance tests at coarse voxels, for a measured reason.

[Chapter 3](03-mathematical-toolkit.md) is written. Two of its labs fail a check written before the run, one set tighter than the arithmetic can reach and one resting on a wrong prediction. The chapter gives the cause of each and keeps both checks as written.

[Chapter 4](04-rotations-and-frames.md) is written, with a small transform library and its property tests. Its interpolation lab fails a check written before the run, for a measured reason.

[Chapter 5](05-geometry-of-3d-data.md) labels every point of the survey as planar, edge, thin or vegetated, and later chapters report errors by those labels. The thin label failed its synthetic test at a 3 cm cylinder. The thresholds were not retuned on the test scene, and the chapter states what each label actually covers.

[Chapter 6](06-lidar-as-a-measuring-instrument.md) compares the QT64's manual with 342 raw sweeps. The return mode is settled from the echo order, and the range noise is measured on surveyed planar patches. The rings sit up to 0.48° away from the manual's design elevations, which fails a tolerance set before the run.

[Chapter 7](07-cameras.md) builds the fisheye camera model and compares two calibrations of the three cameras. They disagree on the principal point by up to 5.7 px. A plumb-line check was withdrawn before its full run, because it could not have resolved its own tolerance.

[Chapter 8](08-inertial-sensing.md) measures the IMU against the reference trajectory, since the operator never stood still. Pure integration drifts 16 m in 10 s, and 1.1 m once the biases are removed. The predicted growth law failed because the reference's velocity is good to only a few cm/s, which the chapter measures.

[Chapter 9](09-calibration-and-time-synchronisation.md) projects LiDAR edges into the three cameras. The clocks agree within 2 ms. One camera seems rolled 0.3° against its published calibration, and pitch and yaw turn out to be inseparable from the intrinsics.

[Chapter 10](10-the-oxford-spires-dataset.md) surveys the dataset and re-runs the trajectory table of its paper, all 32 values. One of them turns out to measure a scale error. The chapter also fixes the course's held-out sequences.

[Chapter 11](11-reading-the-data-correctly.md) checks every byte of the 6,828 raw sweeps and rebuilds the LiDAR's firing grid. A quarter of the firings left no return. Most of those are sky, and one small block is probably the operator's hand.

[Chapter 12](12-evaluating-a-3d-reconstruction.md) takes the dataset's own map evaluation apart. The course's metrics reproduce the official code exactly, and the benchmark script as published fails on import. A known shift of the map moves the score by about what geometry predicts, but less than a plane model says once the shift reaches 10 cm.

[Chapter 13](13-experiments-statistics-and-reproducibility.md) measures how much the score moves when nothing changes, from two maps of the same walk. Treating map points as independent understates the error more than a hundred times. A paired comparison on Keble College 04 can show a difference of 0.0017 in precision, and a 1 cm shift of the whole map is smaller than that.

[Chapter 14](14-motion-distortion-and-de-skewing.md) de-skews every sweep with the pose at each return's own time and measures what cheaper approximations cost. The setting is chosen without the survey, and per-return wins on both measures used. The survey, opened once afterwards, gives it a precision at 5 cm of 0.825 against 0.689 for one pose per sweep.

[Chapter 15](15-accumulating-a-point-cloud-map.md) puts every return of the walk into one map, 172 million points at 1 cm. Against the survey it has a precision of 0.807 and a recall of 0.910 at 5 cm. Three per cent of the map lies more than 20 cm off, mostly along façades. Outlier removal trades recall for precision without removing most of it, and the chapter's two attempts to explain it are reported with their failed checks.

[Chapter 16](16-surfaces-from-points.md) builds surfaces from that map three ways, by Poisson reconstruction, ball pivoting and a visibility cut of Delaunay tetrahedra. None of them agrees with the survey more often than the 5 cm voxels it was built from. Trimmed Poisson comes closest, within what the comparison can detect.

[Chapter 17](17-occupancy-and-free-space.md) uses the space each beam crossed to remove what a later beam saw through, with OctoMap's model. On the whole walk it removes 47 % of the voxel map and raises precision from 0.553 to 0.655, but a filter that removes the same number of thinly seen voxels and casts no ray does better on precision and on recall. Surfaces seen at a grazing angle are carved away with the transients.

[Chapter 18](18-truncated-signed-distance-fusion.md) averages short ramps of signed distance around every return and meshes the zero crossing, with the projective distance and with the straight-line distance VDBFusion uses. On the whole walk both fused meshes raise precision from 0.553 to 0.593 and lower recall from 0.905 to 0.842, a worse trade than Chapter 17's return-count filter. The straight-line distance fails the plane check, 2.1 mm against 2 mm, by its own geometry.

[Chapter 19](19-vdbfusion-on-spires.md) runs the published VDBFusion library on the walk with the settings of its own Newer College example. Its minimum weight trades recall for precision: at 5 cm with duplicates removed the mesh scores precision 0.838 and recall 0.770, against 0.553 and 0.905 for the voxel means, and vegetation and thin structures lose more than half their recall. Keeping every return or only the first return moves both scores by 0.01 to 0.05.

[Chapter 20](20-error-against-the-number-of-observations.md) fuses one region with 1/32 to all of the sweeps under four simulated conditions and the real returns. Under static geometry with range noise the error over a fixed footprint falls with a slope of −0.37 in log-log. A 2 cm range bias flattens it, and so do the real returns, which reach only −0.09 while precision falls from 0.86 to 0.63. Keeping every return, Huber weights, keyframes only and a count filter before fusion leave the slope unchanged; the count filter and keyframes raise precision at the full walk, and Part F is held to beating them.

[Chapter 21](21-from-em-to-variational-em.md) derives EM from a lower bound and shows what its monotone ascent does and does not promise. It then fits each voxel of Chapter 20's region with a Gaussian plus outliers (EM), a Student-t (ECM), a variational mixture and a one-pass online mixture. On 713 million distances all of them lower precision against the plain average, by 0.011 to 0.10. The mixture and the t raise recall by 0.010 to 0.016, more than the lab predicted. A perturbation of $10^{-12}$ m in the starting values sends 1.9 % of one square's voxels to a different maximum.

[Chapter 22](22-the-physical-firing-model.md) writes down the model Part F fits: the probability that a firing reports nothing, one echo or a first and a last echo, given surface elements with existence, backscatter and transmittance, a receiver that merges close pulses, and foreground and clutter. The probabilities sum to one, by proof and by a separate sampler. On all 6,828 sweeps the nearer echo of a pair is stamped first in all but 6 of 8.5 million pairs, and every pair of identical range has identical intensity.

[Chapter 24](24-range-error-and-identifiability.md) asks which systematic range errors the walk can identify without the survey. The incidence term and the offset cannot be separated when every surface has a free position, so only the scale and their difference are estimated. The scale's first estimate, 0.016, came from noise in the regressor, an errors-in-variables bias that a known answer built around the pipeline could not catch. Corrected, the scale is 0.0010 ± 0.0004 and the offset difference 3.66 ± 0.03 cm under the reference poses. With free poses the scale's variance grows 3,752-fold, because a small rotation looks like a scale error.

Chapter 23 is being run and is published next. Chapters 25 to 42 are specified in the [outline](toc.md) and not yet written.
