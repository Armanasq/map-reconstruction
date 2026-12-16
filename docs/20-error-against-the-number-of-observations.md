# 20. Error against the number of observations

Chapters 18 and 19 fused every sweep of the walk and scored the result once. A running mean of signed distances should get better with each observation if the observations are unbiased and independent, and it should stop improving, or get worse, if they are not. This chapter measures which of the two happens on the Spires walk. It fuses one region with 1/32, 1/16, 1/8, 1/4, 1/2 and all of the sweeps, under four simulated conditions with a known error and under the real returns, and asks how the error falls with the number of sweeps. It then runs five simple explanations as methods and assigns the real returns that miss the survey to causes. The answer decides what Part F has to beat.

Two hypotheses are kept apart from the start. With static geometry and a calibrated observation model, more observations should reduce the error. With contamination and systematic error, a method can at best degrade more slowly than another, and no one should expect it to improve.

## 20.1 Five conditions

The region is chosen by a rule that reads no survey: the 2 × 2 block of Chapter 16's 25 m squares with the most returns once duplicates are removed. It spans 50 m east by 50 m north, from 50 m west of the start to the start and from 25 m south to 25 m north of it. It holds 73,859,405 of the walk's 202,706,152 duplicate-free returns, 36 %, from 6,345 of its 6,825 sweeps. Each square is fused with the returns of its neighbours within 0.4 m, as in Chapter 18, and the fusion is Chapter 18's: projective distance, 5 cm voxels, a 15 cm truncation, unit weights and its edge rule for meshing.

The levels of observation are the sweeps whose index $i$ has $i \bmod k = 0$, for $k$ = 32, 16, 8, 4, 2 and 1, so each level holds about twice the sweeps of the one before. At $k = 8$ the offsets 1 and 2 are fused too, three disjoint subsets of the same size.

Conditions 1 to 4 are simulations built from the real returns, each with an error that is known by construction:

1. Static. Each return is moved along its own ray onto the plane fitted to its 16 nearest survey points within 10 cm and then given Gaussian range noise of 2 cm, the precision the QT64 manual states. A return is dropped if fewer than 6 survey points are near, if its ray meets the plane at less than 6°, or if it would move more than 10 cm
2. Walkers. Condition 1 with ten synthetic people, upright cylinders of radius 0.3 m, each walking a straight line at 1.2 m/s for 60 s past a random point near the path. A ray that meets a walker ends on it; at every sweep 155,848 returns were replaced
3. Range bias. Condition 1 with every range 2 cm too long
4. Pose error. Condition 1 with every sweep moved rigidly about its first origin by 2 cm per axis and 0.2° about each axis, drawn independently for each sweep
5. Real returns. The returns as recorded

Conditions 1 to 4 use the survey to make their input. That is simulation, not reconstruction input: no method under test sees the survey, and the real condition uses none of it.

The error of a mesh vertex is its distance to the plane fitted to its 16 nearest survey points within 10 cm (at least 6 points; otherwise to its nearest survey point). Section 20.2 explains why the plane is used instead of the nearest survey point. Each curve is measured twice. The first measure takes every vertex of each mesh. The second, the main one, keeps only the vertices inside a fixed footprint: the 5 cm voxels that hold a vertex at the sparsest level ($k = 32$) of the same condition or method. Without the footprint, a denser level adds surfaces that a sparser one never reached. Those are often distant and oblique, and they raise the median error even where every surface the two levels share improved.

<figure>
<img src="../assets/ch20/obs.webp#only-light" alt="Two log-log panels of median vertex error over the fixed footprint against sweeps fused, from about 200 to 6,345. Left, five conditions: static and walkers fall together from 7.6 to 2.1 mm, pose error falls from 15.1 to 4.1 mm, range bias stays near 11 mm, and the real returns fall only from 19.1 to 13.9 mm. Right, the real returns and four methods: every return, Huber weights and the count filter lie on the baseline, and keyframes only lies lower with fewer sweeps, from 15.9 to 11.6 mm.">
<img src="../assets/ch20/obs-dark.webp#only-dark" alt="Two log-log panels of median vertex error over the fixed footprint against sweeps fused, from about 200 to 6,345. Left, five conditions: static and walkers fall together from 7.6 to 2.1 mm, pose error falls from 15.1 to 4.1 mm, range bias stays near 11 mm, and the real returns fall only from 19.1 to 13.9 mm. Right, the real returns and four methods: every return, Huber weights and the count filter lie on the baseline, and keyframes only lies lower with fewer sweeps, from 15.9 to 11.6 mm.">
<figcaption><b>Figure 20.1.</b> Median distance of the mesh vertices to the local survey plane, over the fixed footprint of each line's sparsest level, against the number of sweeps fused. The number at the end of each line is its slope in log-log. Left, the five conditions; the static and walkers lines coincide. Right, the real returns with the four methods of Section 20.3. Keyframes only has fewer sweeps at each level because it keeps a sweep only after 0.5 m of travel.</figcaption>
</figure>

<!-- generated:conditions-table -->
| Condition or method | sweeps at k = 1 | median error, k = 32 to 1 (mm) | slope (se) | area (mm) | subsets at k = 8 (mm) | slope, all vertices (se) | precision, recall at k = 1 |
|---|---:|---|---:|---:|---|---:|---|
| 1 static | 6,345 | 7.6, 5.9, 4.4, 3.4, 2.6, 2.1 | -0.373 (0.011) | 4.2 | 4.4, 4.1, 4.1 | -0.258 (0.016) | 0.925, 0.915 |
| 2 walkers | 6,345 | 7.6, 5.9, 4.4, 3.4, 2.6, 2.1 | -0.373 (0.011) | 4.2 | 4.4, 4.1, 4.1 | -0.220 (0.018) | 0.875, 0.915 |
| 3 range bias | 6,345 | 12.1, 11.4, 10.9, 10.9, 10.6, 10.6 | -0.036 (0.005) | 11.0 | 10.9, 10.9, 10.9 | -0.019 (0.007) | 0.920, 0.918 |
| 4 pose error | 6,345 | 15.1, 11.6, 8.9, 6.6, 5.1, 4.1 | -0.381 (0.012) | 8.4 | 8.9, 8.1, 8.1 | -0.049 (0.030) | 0.827, 0.904 |
| 5 real returns | 6,345 | 19.1, 17.1, 15.6, 14.6, 14.1, 13.9 | -0.093 (0.008) | 15.6 | 15.6, 14.9, 14.6 | +0.181 (0.029) | 0.629, 0.860 |
<!-- /generated:conditions-table -->

Under static geometry the error falls steadily, from 7.6 mm at 198 sweeps to 2.1 mm at 6,345, a slope of −0.373 (standard error 0.011). The square-root law of a mean predicts −0.5. The prediction written before the full run was a slope between −0.5 and −0.3, because the survey's own noise sets a floor, and it held. The walkers leave the footprint curve unchanged to the last digit: a walker meets few rays at any voxel the sparsest level already meshed. They do cost precision, 0.049 at every sweep (standard error 0.024, below), because their surfaces enter the mesh elsewhere.

Range bias flattens the curve, as predicted: 12.1 mm to 10.6 mm, slope −0.036. A mean of biased distances converges to the bias.

Pose error did not flatten the footprint curve, and that half of the prediction failed. The error starts twice as high, 15.1 mm, and falls with a slope of −0.381, like condition 1. Each sweep's pose error here is drawn independently with zero mean, so a voxel seen by many sweeps averages it out like range noise. Over every vertex the curve is flat (slope −0.049), because the misplaced surfaces add voxels outside the footprint, and precision at every sweep is 0.098 lower than under condition 1. A pose error that is correlated from sweep to sweep, as drift is, would not average out. This chapter does not test that.

The real returns behave like range bias, not like noise: 19.1 mm to 13.9 mm, slope −0.093 (standard error 0.008). Precision falls from 0.855 to 0.629 as the sweeps grow 32-fold, while recall rises from 0.710 to 0.860. More data reaches more surfaces and also adds geometry the survey does not have.

## 20.2 Three measures of a curve

The slope is fitted by least squares to the log of the median error against the log of the number of sweeps over the six levels, and its standard error comes from 2,000 resamples of 10 m blocks. The area is the trapezoid of the median error over $\log_2$ of the number of sweeps, divided by the span, so it is the average error across the levels in millimetres. The third measure was planned as sensitivity to the order in which observations arrive. The fusion is a running mean, so the order cannot matter, and check S2 confirms it on the real returns of one square fused forward and in reverse: every voxel's mean agrees to $1.7 \times 10^{-16}$ m and the triangles are the same. The measure kept is the spread of the median error over the three disjoint subsets at $k = 8$, which shows how much the answer depends on which sweeps were used. It is 0.25 mm under condition 1 and 1.0 mm on the real returns.

The vertex error is measured to a local survey plane rather than to the nearest survey point, and the reason is a finding of the smoke runs. Survey points held out of the 1 cm survey lie a median 10.2 mm from their nearest remaining neighbour but 2.2 mm from the plane of their 16 nearest. Distance to the nearest point therefore cannot resolve errors below about 1 cm. The lab's history gives the details.

## 20.3 Simple explanations, run as methods

If the real curve is flat because of something simple, removing that thing should bring back the slope of condition 1. Four explanations are run as methods on the real returns at every level:

- every return, duplicates kept, against the baseline that removes them
- keyframes only, a sweep kept when the sensor has moved 0.5 m since the last kept one
- Huber weights, a second pass that weights each update by $\min(1, 2\,\text{cm}/|d - D_1|)$, with $D_1$ the first pass's mean
- a count filter that removes, before fusion, each return whose 10 cm voxel holds returns of fewer than 3 sweeps, a dynamic-object removal that needs no survey

Free-space carving is not run. Chapter 17 found it costly at the scale of the walk, and inside a fusion it would need every ray of the walk through the region, not only the rays that end in it.

<!-- generated:methods-table -->
| Condition or method | sweeps at k = 1 | median error, k = 32 to 1 (mm) | slope (se) | area (mm) | subsets at k = 8 (mm) | slope, all vertices (se) | precision, recall at k = 1 |
|---|---:|---|---:|---:|---|---:|---|
| baseline (duplicates removed) | 6,345 | 19.1, 17.1, 15.6, 14.6, 14.1, 13.9 | -0.093 (0.008) | 15.6 | 15.6, 14.9, 14.6 | +0.181 (0.029) | 0.629, 0.860 |
| every return | 6,345 | 18.9, 16.9, 15.4, 14.6, 14.1, 13.9 | -0.087 (0.008) | 15.5 | 15.4, 14.6, 14.6 | +0.187 (0.029) | 0.627, 0.862 |
| keyframes only | 1,298 | 15.9, 15.4, 14.1, 13.1, 11.9, 11.6 | -0.100 (0.011) | 13.7 | 14.1, 12.6, 12.6 | +0.112 (0.021) | 0.750, 0.852 |
| Huber weights | 6,345 | 19.1, 17.1, 15.6, 14.9, 14.4, 14.1 | -0.086 (0.008) | 15.7 | 15.6, 14.9, 14.9 | +0.182 (0.029) | 0.629, 0.864 |
| count filter | 6,306 | 18.6, 16.9, 15.4, 14.6, 14.1, 13.9 | -0.085 (0.008) | 15.4 | 15.4, 14.9, 14.6 | +0.106 (0.023) | 0.682, 0.855 |
<!-- /generated:methods-table -->

<!-- generated:pairs-table -->
| Comparison at every sweep | precision difference (se) | recall difference (se) |
|---|---:|---:|
| every return − baseline | -0.0014 (0.0003) | +0.0016 (0.0005) |
| keyframes only − baseline | +0.1217 (0.0164) | -0.0084 (0.0054) |
| Huber weights − baseline | -0.0000 (0.0002) | +0.0034 (0.0005) |
| count filter − baseline | +0.0528 (0.0065) | -0.0049 (0.0013) |
| 2 walkers − 1 static | -0.0492 (0.0244) | -0.0000 (0.0000) |
| 3 range bias − 1 static | -0.0044 (0.0009) | +0.0028 (0.0006) |
| 4 pose error − 1 static | -0.0979 (0.0091) | -0.0112 (0.0010) |
<!-- /generated:pairs-table -->

None of them brings the slope back. Every return, Huber weights and the count filter all lie within 0.008 of the baseline's −0.093, about one standard error, and keyframes only gives −0.100. The differences they make show at a fixed number of sweeps instead. The count filter raises precision at every sweep by 0.053 (standard error 0.007) for 0.005 of recall. Keyframes only raises it by 0.122 (0.016) for 0.008 of recall, which the comparison cannot tell from zero. Keyframes only fuses 1,298 sweeps, though, and the baseline at a similar count, 1,586 sweeps at $k = 4$, has precision 0.731 and recall 0.854 against keyframes' 0.750 and 0.852. Most of the keyframe gain is therefore fewer sweeps, and fewer sweeps is the failure this chapter is about. Huber weights change precision by less than 0.001.

## 20.4 Where the off-survey returns come from

Of the region's real returns, 10,689,346 (14.5 %) have no survey point within 5 cm. One million of them, drawn at random, are each given one cause by rules applied in this order:

- second surface: the later echo of a pair whose two echoes differ
- range bias: a survey point within 5 to 15 cm of the return lies within 2 cm of its ray
- mixed pixel: the ray passed within 3 cm of a survey point in the last metre before the return, and a survey point lies within 3 cm of the ray in the 3 m beyond it
- foreground: only the latter, a surveyed surface behind the return and nothing it grazed
- unsurveyed: neither, geometry the survey does not hold

<!-- generated:attribution-table -->
| Cause | returns | share |
|---|---:|---:|
| second surface | 143,573 | 14.4 % |
| range bias | 307,272 | 30.7 % |
| mixed pixel | 25,090 | 2.5 % |
| foreground | 227,695 | 22.8 % |
| unsurveyed | 296,370 | 29.6 % |
| all sampled | 1,000,000 | 100 % |
<!-- /generated:attribution-table -->

Range bias, in this rule's sense a return off the surface along its own ray, is the largest share at 30.7 %. It is followed by geometry the survey does not hold (29.6 %) and returns in front of a surveyed surface (22.8 %). Mixed pixels at edges are rare at 2.5 %. The rules are geometric and do not prove a mechanism. A return that is "range bias" here may come from a biased range or from a pose that is wrong along the ray, and "foreground" includes people, branches and dust. A misregistration between the walk's reference poses and the survey would also look like range bias. This chapter does not separate those.

## 20.5 The decision

The failure on real data is that more sweeps do not help. The error over a fixed footprint falls with a slope of −0.093 against −0.373 for static geometry, and precision falls by 0.23 while recall rises by 0.15. No simple explanation removes it: none of the four methods changes the slope by more than its standard error. Two of them reduce the precision loss at the full walk, the count filter and keyframes only. The second does it mostly by using fewer sweeps.

Part F is therefore held to two things on this region at every sweep. It must have a footprint error curve that falls faster than the baseline's, measured as here. It must also have a higher precision than the count filter (0.682) and keyframes only (0.750) at a recall no lower than theirs (0.855 and 0.852). The real curve has the flat shape of condition 3 and the attribution puts the largest share of off-survey returns on errors along the ray. So the range model and the second echo are the parts of Part F's sensor model with the most room to show a difference. That is an expectation, not a result.

## The lab

`labs/ch20/obs.py` runs the whole chapter. It exports the walk's returns once with Chapter 19's exporter, chooses the region, builds the five conditions with fixed random seeds, fuses each square at each level for each condition and method, and scores the meshes. Precision and recall are Chapter 16's at 5 cm, counted per square against the square's own samples. Every fusion is stored on disk when it finishes, so an interrupted run resumes where it stopped. `pairs.py` computes the paired differences at every sweep from the stored fusions. The checks, written before the first run:

- S1, a known answer: Chapter 18's plane with 1 cm noise, fused from every $k$-th position for $k$ = 32, 16, 8 and 4. The slope of the log median error against the log of the returns is within −0.5 ± 0.1
- S2, a known answer: one square of the real returns fused in reverse order gives the same mean in every voxel to $10^{-9}$ m and the same triangles
- A1, accounting: the region's returns equal the sum of Chapter 18's returns over its four squares, 73,859,403, and each level's returns equal the sum of its sweeps'
- A2, accounting: in condition 2 every replaced return became shorter, and some were replaced
- R1, reproduction: the baseline at every sweep gives Chapter 18's triangle count for projective distance in each square
- S3, added before the second smoke run: condition 1 without noise puts the returns of the largest square a median of at most 5 mm from the survey
- P1 and P2, for `pairs.py`: the precision and recall recomputed from the blocks equal the lab's to $10^{-12}$, and the baseline minus itself is 0 with a standard error of 0

S2, A2, R1, P1 and P2 pass on the smoke and the full run. S1, S3 and A1 failed.

S1 gave a slope of −0.606. `diag_s1.py` tested whether the law of a mean, error proportional to $\sigma/\sqrt{W}$ with $W$ the updates of a voxel, held at each level. It held from $k = 16$ down, with the scaled error between 8.1 and 8.8 mm. At $k = 32$ a voxel has a median of 5 updates, noise adds zero crossings, and the error is 22 % higher. Over $k$ = 16 to 4 the slope is −0.52. S1 stays failed: its criterion included $k = 32$.

S3 gave 7.6 mm on the smoke run and 6.85 mm on the full run. `diag_floor.py` found the cause described in Section 20.2: survey points held out of the survey lie 10.2 mm from their nearest neighbour, so a nearest-point distance cannot fall to 5 mm. The snapped returns lie 0.57 mm from the local plane. S3 stays failed. The vertex error was moved to the local plane before the full run.

A1 passed on the smoke run and failed on the full run by 2 returns: 73,859,405 against 73,859,403. `diag_a1.py` tested a rounding hypothesis. Chapter 16 placed each return in its square from its float64 coordinates and then stored it as float32; this chapter places it from the float32 value. Exactly 2 returns enter the region this way and none leave it, the farther one 0.64 µm from an edge. A1 stays failed. The fusions are not affected: the two returns are halo returns in Chapter 18 and enter the same fusion either way, which is why R1 matches every triangle.

Earlier runs found four more problems, each by a test, and the lab's history records them. The first static curve was flat at 15.9 mm because the simulation had moved each return to the depth of its nearest survey point, which leaves it off the surface on oblique rays (`diag_static.py`). R1 first failed by up to 8 of 486,825 triangles because Chapter 16's buckets are float32 and this chapter had not rounded the same way. The first full run stopped on an invalid multiply in the walker code. The second was stopped by the memory limit with two of the largest fusions at once. The fixed footprint was added before the full run, after a smoke run showed the all-vertex median rising at the densest levels as new surfaces entered.

The full run produced no warnings.

## Run it yourself

```bash
SPIRES_ROOT=<dataset root> python -W error -m labs.ch20.obs runs --smoke
SPIRES_ROOT=<dataset root> OBS_WORKERS=2 python -W error -m labs.ch20.obs runs
python -W error -m labs.ch20.pairs runs
python -W error -m labs.ch20.diag_s1
SPIRES_ROOT=<dataset root> python -W error -m labs.ch20.diag_static runs --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch20.diag_floor runs --smoke
python -W error -m labs.ch20.diag_a1 runs
python labs/ch20/chart.py runs
```

The lab reads the survey from the dataset, and Chapter 18's records from its run directory, or from `results/ch18` when Chapter 18 has not been run. The published full run took 4 hours 53 minutes on the course's compute server with two fusions at a time and the largest ones alone, and peaked at 19.1 GB. The smoke run takes 12 minutes.

| File and key | Value |
|---|---|
| `ch20/obs/full/obs.json`, `region.returns_dedup` | 73859405 |
| `ch20/obs/full/obs.json`, `curves_footprint.static.slope` | -0.373262 |
| `ch20/obs/full/obs.json`, `curves_footprint.real.slope` | -0.092583 |
| `ch20/obs/full/obs.json`, `attribution.off_survey` | 10689346 |
| `ch20/obs/full/pairs.json`, `pairs["countfilter - real"].precision.diff` | 0.052796 |

## Exercises

1. Under condition 1 the median error fell from 7.6 mm to 2.1 mm while the sweeps grew from 198 to 6,345. What slope does that imply, and what ratio would the square-root law have given?
   *Answer: $\log(2.125/7.625)/\log(6345/198) = -0.37$; the law gives $\sqrt{32} = 5.7$ against the 3.6 measured*
2. Under condition 3 the median error settles at 10.6 mm with a range bias of 20 mm. If the error of a vertex were the bias times the cosine of the angle between ray and surface normal, what median angle would that imply?
   *Answer: $\cos\theta = 10.6/20 = 0.53$, so about 58°. This is a calculation, not a measurement of the walk's angles*
3. On the real returns precision fell from 0.855 to 0.629 while recall rose from 0.710 to 0.860. How can more data make both changes at once?
   *Answer: recall counts survey points that a sample reaches, so it rises as more surfaces are seen. Precision counts samples near the survey, so it falls as more of the new geometry is not in the survey: people, vegetation, second surfaces and returns off along the ray*
4. The paired standard error of the count filter minus the baseline is 0.0065 in precision. What is the smallest difference this comparison detects?
   *Answer: $2.8 \times 0.0065 = 0.018$*
5. Pose error drawn independently for each sweep averaged out over the footprint. Design a pose error that would not, and say what you expect its curve to look like.
   *Expected answer, not measured: an error that drifts slowly, a random walk in position over the walk, or a constant offset per pass of the same place. Sweeps that see a voxel then share most of their error, so the curve flattens at the size of the shared part, like condition 3*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Curless, B. and Levoy, M. (1996). A volumetric method for building complex models from range images. *SIGGRAPH*. The running mean of signed distances whose behaviour with more observations this chapter measures. [I]
- Huber, P. J. (1964). Robust estimation of a location parameter. *Annals of Mathematical Statistics* 35(1), 73–101. The weights of Section 20.3. [I]
- Hesai Technology. QT64 user manual, editions Q01-en-220410 and Q01-en-241210. The 2 cm range precision of condition 1. [P]

## State of this chapter

| Item | Status |
|---|---|
| 20.1 | five conditions on one region of 36 % of the returns, six levels each, scored on the full walk |
| 20.2 | slope, area and subset spread with block-bootstrap errors. Order sensitivity is zero by construction, and S2 confirms it |
| 20.3 | four methods run at every level. Free-space carving not run, for the reason given |
| 20.4 | one million off-survey returns attributed by geometric rules |
| 20.5 | decision taken: no simple explanation removes the failure. Part F is held to the baseline's slope and to the count filter's and keyframes' precision at their recall |
| Lab | S2, A2, R1, P1 and P2 pass on the smoke and the full run. S1 (−0.606), S3 (6.85 mm) and A1 (2 returns) failed, and a cause test found each cause. The prediction for pose error failed on the footprint curve |
| Figures | Figure 20.1, light and dark |
| Re-run | from a clean clone of commit `ef18021`: obs and pairs, smoke and full, identical to the published run (timings aside), `dirty: false`; `diag_a1` and `diag_s1` reproduce the numbers above. `diag_static` and `diag_floor` failed there because they read Chapter 18's records only from a run directory; after the fix in commit `c066c36` a second clean clone ran them (held-out survey 10.2 mm, snapped returns 0.57 mm, as above), reran the obs smoke identically and passed all 86 tests. Records in `results/ch20` |
