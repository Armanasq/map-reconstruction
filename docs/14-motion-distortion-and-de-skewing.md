# 14. Motion distortion and de-skewing

Part D builds the first map of Keble College from the reference poses, with no estimation at all. If that map is poor, no later method can be blamed. This chapter handles the one correction it cannot do without.

## 14.1 A sweep taken while walking is not a snapshot

The QT64 turns once in about 100 ms, between 96 and 102 ms on this sequence (Chapter 11), and every return carries a time stamp. The operator walked at a median 1.22 m/s (Chapter 8) and turned the rig at a median 17.8° per second (Chapter 1). Between a sweep's first and last return the sensor moves about 12 cm and turns about 1.8°. At 20 m, 1.8° is 63 cm.

Placing all of a sweep's returns with one pose ignores this. The return taken at the start of the sweep and the one taken at its end are put in the frame of a sensor that was in neither place. Walls come out bent, and where the sweep's last azimuth meets its first, at 82° on this sensor (Chapter 11), a single wall shows a step. Chapter 1 measured the effect on 20 sweeps: by range band, the median distance to the survey was 1.9 to 4.5 cm with a pose per return and 2.7 to 6.6 cm with one pose per sweep, the gap widest at long range.

## 14.2 Per-return de-skewing

The fix is to use, for each return $i$, the pose at its own time $t_i$:

$$\mathbf w_i = \mathbf T_{WB}(t_i)\,\mathbf T_{BL}\,\mathbf p_i ,$$

with $\mathbf p_i$ the return in the LiDAR frame, $\mathbf T_{BL}$ the LiDAR's mounting on the base, and $\mathbf T_{WB}(t)$ the base pose, interpolated from the 20 Hz reference trajectory with slerp for rotation and a straight line for position (Chapter 4). Every return then has its own sensor origin too,

$$\mathbf o_i = \mathbf T_{WB}(t_i)\,\mathbf T_{BL}\,(0, 0, 0, 1)^\top ,$$

and the segment from $\mathbf o_i$ to $\mathbf w_i$ is the beam. Methods in Parts E and F that carve free space along beams need $\mathbf o_i$, not the sweep's average origin. The two echoes of one firing are stamped 166.65 µs apart, a habit of the driver rather than of the sensor (Chapter 6). At walking speed that separates their computed origins by 0.2 mm, well within any map's resolution.

Per-return de-skewing is exact only if the trajectory is. It inherits the reference's error, 1–2 cm by the dataset paper's estimate, and its 20 Hz sampling: between two samples the motion is assumed smooth.

## 14.3 Cheaper approximations, and what each costs

Odometry pipelines rarely have a pose at every return's time, so they approximate. The simplest is one pose per sweep, which corrects nothing and is kept here as the control. Time bins cut the sweep into $K$ slices and give each slice the pose at its centre, so a return is at most half a slice from its bin's time, $\delta t \le \tau / 2K$ for a sweep of length $\tau$. Constant velocity interpolates between the poses at the sweep's first and last return and is exact if the motion is uniform over the 100 ms. KISS-ICP uses it, with the velocity taken from the previous two scans (Vizzo et al., 2023). LiDAR-inertial methods drop the uniform-motion assumption: FAST-LIO and FAST-LIO2 propagate the IMU's measurements backwards to "the sampling time of every single point in a scan" (Xu et al., 2022, Section I).

For a time error $\delta t$, a return at range $r$ moves by at most $(v + \omega r)\,\delta t$ for speed $v$ and rotation rate $\omega$. With 25 bins, $\delta t \le 2$ ms, and at the walk's median motion a return at 20 m can be off by $(1.22 + 0.31 \cdot 20) \times 0.002 \approx 1.5$ cm. The lab measures the actual displacement of every return of the sequence instead of trusting the bound.

The table gives, for each method, how far it puts a return from where the pose at the return's own time puts it: median and 99th percentile in millimetres, by range, over the 202.7 million returns between 1 and 60 m left after removing duplicates. The percentiles are read from a histogram with 100 bins per decade, so they are good to about 2 %. With one pose per sweep the median is 34 mm close to the sensor and 275 mm at 40–60 m. Each step in the number of bins cuts the error roughly in proportion, as $\delta t \propto 1/K$ says it should: 25 bins leave a median of 6.6 mm at 20–40 m and a 99th percentile of 46 mm. The second is above the 1.5 cm bound, which holds only at 20 m and at the median motion.

Constant velocity does worse than five bins. In the lab it interpolates between the reference poses at the sweep's first and last return, so its only error is that the motion is not uniform over 100 ms, and the table measures exactly that: a median of 36 mm at 10–20 m. Chapter 1 found one sweep that turned at 64° per second in its first 50 ms and 31° per second in the next. KISS-ICP's version, which takes the velocity from the two previous scans, has to predict the motion as well, so its error should be larger still (Exercise 5).

<!-- generated:displacement-table -->
| Method | 1-5 m | 5-10 m | 10-20 m | 20-40 m | 40-60 m |
|---|---:|---:|---:|---:|---:|
| one pose per sweep | 33.9 / 177.8 | 53.7 / 309.0 | 85.1 / 562.3 | 154.9 / 1148.2 | 275.4 / 1778.3 |
| 2 time bins | 17.4 / 91.2 | 25.1 / 151.4 | 31.6 / 275.4 | 75.9 / 562.3 | 109.6 / 891.3 |
| 5 time bins | 6.6 / 34.7 | 9.8 / 63.1 | 17.8 / 120.2 | 31.6 / 229.1 | 50.1 / 354.8 |
| 10 time bins | 3.4 / 17.4 | 5.0 / 31.6 | 8.7 / 60.3 | 16.2 / 114.8 | 26.9 / 182.0 |
| 25 time bins | 1.3 / 6.9 | 2.0 / 12.6 | 3.5 / 24.0 | 6.6 / 45.7 | 10.7 / 74.1 |
| constant velocity | 7.2 / 55.0 | 15.5 / 114.8 | 36.3 / 234.4 | 69.2 / 467.7 | 138.0 / 776.2 |
<!-- /generated:displacement-table -->

## 14.4 Choosing the setting without the survey

The survey is the course's reference, and anything tuned against it is then scored against what it was fitted to. So the setting is chosen with two measures that use only the sensor data and the trajectory, and the survey is opened once afterwards.

The first measure compares consecutive sweeps. Two sweeps 100 ms apart see almost the same scene. If both are de-skewed correctly, their returns lie on the same surfaces, and the median distance from one sweep's returns to the other's near neighbours is small. It cannot reach zero, since the rings sample different points of each surface, but a better de-skew lowers it.

The second compares the course's de-skew with another pipeline's. The dataset ships 724 clouds de-skewed by VILENS, the odometry system that produced the reference trajectory's starting point (Wisth et al., 2023). The files do not say what they are. Comparing three of them with the raw sweeps settled it: each is one raw sweep, de-skewed by VILENS with its own estimate of the motion, and written in the base frame at the time in its file name. With the course's per-return de-skew, the median distance from a raw sweep's returns to the matching VILENS cloud was 2.4 to 11.8 mm, and 65 to 95 mm for the sweeps on either side. VILENS de-skewed with its own online motion estimate, not the reference trajectory, and with its own code. It is not fully independent, though: the reference trajectory was built in an offline version of VILENS, by registering its motion-corrected sweeps to the survey (Chapter 10). Agreement with these clouds shows that the course's code applies a motion the same way VILENS does. Whether the motion itself is right, only the survey can say, and 14.5 asks it once.

The decision rule was written before the lab ran: choose the method with the lowest median on both measures, and if they disagree, per-return.

On consecutive sweeps the methods are ordered by the number of bins, and per-return is lowest, but the measure barely separates the best ones: 59.75 mm for per-return against 59.77 mm for 25 bins, with per-return the lower on only 53 % of the 6,824 pairs. Even one pose per sweep is only 6 mm worse, so most of the 60 mm is the sampling difference that this measure was expected to carry. On the VILENS clouds the gaps are larger: per-return is a median 4.5 mm from them, 25 bins 5.3 mm, and per-return is the closer of the two on 96 % of the 724 clouds. Both measures pick per-return on the full sequence, so the rule's tie-break was not needed. It was needed in the smoke run, where on 20 sweeps the consecutive-sweep measure picked 10 bins and the VILENS clouds picked per-return. Later chapters use a pose per return.

<!-- generated:choice-table -->
| Method | consecutive sweeps, median | VILENS, median | VILENS, 90th percentile | closer to VILENS than per-return |
|---|---:|---:|---:|---:|
| one pose per sweep | 66.10 mm | 39.03 mm | 57.0 mm | 0% |
| 2 time bins | 62.15 mm | 22.19 mm | 32.3 mm | 1% |
| 5 time bins | 60.28 mm | 12.35 mm | 18.9 mm | 2% |
| 10 time bins | 59.89 mm | 7.83 mm | 14.1 mm | 2% |
| 25 time bins | 59.77 mm | 5.32 mm | 11.8 mm | 4% |
| constant velocity | 63.08 mm | 18.00 mm | 31.7 mm | 1% |
| pose per return | 59.75 mm | 4.50 mm | 11.0 mm |  |
<!-- /generated:choice-table -->

## 14.5 One look at the survey

Once the decision was in `decision.json`, the lab built four maps from every 20th sweep, 342 sweeps and 10.2 million returns, with the same returns placed four ways, and measured each return's distance to the survey. Two checks were written beforehand: the chosen method had to beat one pose per sweep (V1) and the same method with every time stamp 50 ms late (V2), each by more than 1.96 standard errors of the paired difference, from the block bootstrap of Chapter 13 over 10 m squares.

Per-return de-skewing raises precision at 5 cm from 0.689 to 0.825, a difference of 0.136 with a standard error of 0.0058 (V1, $z = 23$). Against the late time stamps the difference is 0.253 ($z = 31$, V2). Both pass. Constant velocity, not part of either check, falls between them at 0.775. Every method loses precision with range, since a pose error of a fraction of a degree moves a distant return further, but per-return loses least: at 40–60 m it keeps 0.546 where one pose per sweep keeps 0.303.

The standard error of the difference, 0.0058, is ten times the floor of 0.00059 that Chapter 13 measured for two maps made the same way. Chapter 13 expected this: two methods that place returns differently gain and lose in different blocks, and their own paired bootstrap is what counts. Even against that larger error, the gain is 23 standard errors.

<!-- generated:validation-table -->
| Method | median distance | precision at 5 cm | 1-5 m | 5-10 m | 10-20 m | 20-40 m | 40-60 m |
|---|---:|---:|---:|---:|---:|---:|---:|
| pose per return | 23.4 mm | 0.825 | 0.868 | 0.856 | 0.776 | 0.657 | 0.546 |
| constant velocity | 26.2 mm | 0.775 | 0.859 | 0.818 | 0.654 | 0.513 | 0.404 |
| one pose per sweep | 31.8 mm | 0.689 | 0.813 | 0.703 | 0.526 | 0.400 | 0.303 |
| pose per return, 50 ms late | 41.9 mm | 0.572 | 0.747 | 0.560 | 0.339 | 0.253 | 0.199 |
<!-- /generated:validation-table -->

<figure class="plate">
<!-- generated:fig14-1-chart -->
<svg class="chart" viewBox="0 0 640 300" role="img" aria-labelledby="f141t f141d">
<title id="f141t">Precision at 5 cm against the survey, by range band, for four ways of placing the returns</title>
<desc id="f141d">Pose per return: 1-5 m 0.868, 5-10 m 0.856, 10-20 m 0.776, 20-40 m 0.657, 40-60 m 0.546. Constant velocity: 1-5 m 0.859, 5-10 m 0.818, 10-20 m 0.654, 20-40 m 0.513, 40-60 m 0.404. One pose per sweep: 1-5 m 0.813, 5-10 m 0.703, 10-20 m 0.526, 20-40 m 0.400, 40-60 m 0.303. Pose per return, 50 ms late: 1-5 m 0.747, 5-10 m 0.560, 10-20 m 0.339, 20-40 m 0.253, 40-60 m 0.199.</desc>
<line class="grid" x1="52" x2="440" y1="256.0" y2="256.0"/><text class="tick" x="46" y="260.0" text-anchor="end">0.0</text>
<line class="grid" x1="52" x2="440" y1="208.4" y2="208.4"/><text class="tick" x="46" y="212.4" text-anchor="end">0.2</text>
<line class="grid" x1="52" x2="440" y1="160.8" y2="160.8"/><text class="tick" x="46" y="164.8" text-anchor="end">0.4</text>
<line class="grid" x1="52" x2="440" y1="113.2" y2="113.2"/><text class="tick" x="46" y="117.2" text-anchor="end">0.6</text>
<line class="grid" x1="52" x2="440" y1="65.6" y2="65.6"/><text class="tick" x="46" y="69.6" text-anchor="end">0.8</text>
<line class="grid" x1="52" x2="440" y1="18.0" y2="18.0"/><text class="tick" x="46" y="22.0" text-anchor="end">1.0</text>
<text class="tick" x="72.0" y="272" text-anchor="middle">1-5 m</text>
<text class="tick" x="159.0" y="272" text-anchor="middle">5-10 m</text>
<text class="tick" x="246.0" y="272" text-anchor="middle">10-20 m</text>
<text class="tick" x="333.0" y="272" text-anchor="middle">20-40 m</text>
<text class="tick" x="420.0" y="272" text-anchor="middle">40-60 m</text>
<text class="tick" x="246.0" y="294" text-anchor="middle">range of the return</text>
<polyline class="line s1" points="72.0,49.4 159.0,52.3 246.0,71.4 333.0,99.7 420.0,126.1"/>
<circle class="dot s1" cx="72.0" cy="49.4" r="4"><title>pose per return, 1-5 m: 0.868</title></circle>
<circle class="dot s1" cx="159.0" cy="52.3" r="4"><title>pose per return, 5-10 m: 0.856</title></circle>
<circle class="dot s1" cx="246.0" cy="71.4" r="4"><title>pose per return, 10-20 m: 0.776</title></circle>
<circle class="dot s1" cx="333.0" cy="99.7" r="4"><title>pose per return, 20-40 m: 0.657</title></circle>
<circle class="dot s1" cx="420.0" cy="126.1" r="4"><title>pose per return, 40-60 m: 0.546</title></circle>
<polyline class="line s2" points="72.0,51.5 159.0,61.3 246.0,100.3 333.0,133.8 420.0,159.9"/>
<circle class="dot s2" cx="72.0" cy="51.5" r="4"><title>constant velocity, 1-5 m: 0.859</title></circle>
<circle class="dot s2" cx="159.0" cy="61.3" r="4"><title>constant velocity, 5-10 m: 0.818</title></circle>
<circle class="dot s2" cx="246.0" cy="100.3" r="4"><title>constant velocity, 10-20 m: 0.654</title></circle>
<circle class="dot s2" cx="333.0" cy="133.8" r="4"><title>constant velocity, 20-40 m: 0.513</title></circle>
<circle class="dot s2" cx="420.0" cy="159.9" r="4"><title>constant velocity, 40-60 m: 0.404</title></circle>
<polyline class="line s3" points="72.0,62.4 159.0,88.8 246.0,130.8 333.0,160.7 420.0,184.0"/>
<circle class="dot s3" cx="72.0" cy="62.4" r="4"><title>one pose per sweep, 1-5 m: 0.813</title></circle>
<circle class="dot s3" cx="159.0" cy="88.8" r="4"><title>one pose per sweep, 5-10 m: 0.703</title></circle>
<circle class="dot s3" cx="246.0" cy="130.8" r="4"><title>one pose per sweep, 10-20 m: 0.526</title></circle>
<circle class="dot s3" cx="333.0" cy="160.7" r="4"><title>one pose per sweep, 20-40 m: 0.400</title></circle>
<circle class="dot s3" cx="420.0" cy="184.0" r="4"><title>one pose per sweep, 40-60 m: 0.303</title></circle>
<polyline class="line s1" stroke-dasharray="5 4" points="72.0,78.2 159.0,122.7 246.0,175.4 333.0,195.7 420.0,208.5"/>
<circle class="dot s1" cx="72.0" cy="78.2" r="4"><title>pose per return, 50 ms late, 1-5 m: 0.747</title></circle>
<circle class="dot s1" cx="159.0" cy="122.7" r="4"><title>pose per return, 50 ms late, 5-10 m: 0.560</title></circle>
<circle class="dot s1" cx="246.0" cy="175.4" r="4"><title>pose per return, 50 ms late, 10-20 m: 0.339</title></circle>
<circle class="dot s1" cx="333.0" cy="195.7" r="4"><title>pose per return, 50 ms late, 20-40 m: 0.253</title></circle>
<circle class="dot s1" cx="420.0" cy="208.5" r="4"><title>pose per return, 50 ms late, 40-60 m: 0.199</title></circle>
<line class="line s1" x1="448" x2="462" y1="126.1" y2="126.1"/><text class="lab" x="468" y="130.1">pose per return</text>
<line class="line s2" x1="448" x2="462" y1="159.9" y2="159.9"/><text class="lab" x="468" y="163.9">constant velocity</text>
<line class="line s3" x1="448" x2="462" y1="184.0" y2="184.0"/><text class="lab" x="468" y="188.0">one pose per sweep</text>
<line class="line s1" stroke-dasharray="5 4" x1="448" x2="462" y1="208.5" y2="208.5"/><text class="lab" x="468" y="212.5">pose per return, 50 ms late</text>
</svg>
<!-- /generated:fig14-1-chart -->
<figcaption><b>Figure 14.1.</b> Precision at 5 cm against the survey by range band, for the same returns placed four ways: with the pose at each return's own time, with constant velocity across the sweep, with one pose per sweep, and with each return's pose taken 50 ms late (dashed). Code: <code>labs/ch14/deskew.py</code>, <code>chart.py</code>.</figcaption>
</figure>

## 14.6 One input format for every later method

Every method from here on reads sweeps, and most of them need more than a list of points. Occupancy mapping and distance fields carve free space along each beam, and a beam that returned nothing is evidence too: a quarter of the QT64's firing slots are empty, mostly sky (Chapter 11). A list of points throws that away. So the course hands each sweep to later methods as its firing grid: 64 rings, 600 columns 0.6° apart, two echoes, with every empty slot kept.

Each slot carries a time, a sensor origin and a beam direction in the world frame. Occupied slots also carry the range and the de-skewed point of each echo. For an occupied slot the time comes from the return. For an empty one it has to be modelled from the slot's azimuth, and getting that right took four attempts, each set off by the lab's check G2 failing:

- the head turns clockwise, at about −3,700° per second, so time runs against azimuth
- each ring has its own time offset at a given azimuth, between −2.3 and +2.8 ms, so each ring's sweep starts and ends at its own azimuth, up to about 10° from the others
- the rotation rate is not constant within a sweep, and against a straight line the time drifts by up to 0.3–0.5 ms and back
- time stamps step once per pair of columns. Two neighbouring columns of a ring carry the same pair of stamps, $T$ and $T + 0.1667$ ms, so the stamps say when a firing happened only to about 0.3 ms

The model that passed fits a piecewise-linear curve of time against azimuth travel, plus one offset per ring, to the earliest return in each slot. G2 scores it on a random half of the slots that the fit did not see.

The last point is a limit of the data, not of the model. A 0.33 ms error in a return's time, at the walk's median speed and turning rate, moves a return at 20 m by about 2.5 mm. That is below anything this course can measure on a map (Chapter 13), so de-skewing uses the stamps as they are.

The function is `sweep_grid()` in `labs/ch14/deskew.py`. It builds the grid on demand from the raw sweep and the trajectory. At 4.9 MB per sweep in double precision, storing all 6,828 would take 34 GB for no gain.

## The lab

`labs/ch14/deskew.py` de-skews all 6,828 sweeps with every method of 14.3, after removing the duplicated dual returns and keeping 1 to 60 m (Chapter 12). It writes the displacement table, the two measures of 14.4 and the decision, and only then opens the survey. Six checks were written before it ran:

- D0, a known answer: on a synthetic wall seen from a base moving at 1.2 m/s and turning at 45° per second, per-return recovers every point to within $10^{-9}$ m, since slerp and linear interpolation are exact for constant rates
- G1 reproduces Chapter 11: the grids of all sweeps hold 396,712,789 returns in 198,357,993 occupied slots, none with more than two
- G2 tests the model of empty slots where the answer is known: for 99 % of occupied slots the modelled beam is within 0.1° of the first echo and the modelled time within 0.2 ms, scored on slots the fit did not see
- D2 compares with the second pipeline: over the VILENS clouds, the median of per-return's median distances is at most 10 mm, and per-return is closer than one pose per sweep on at least 90 % of clouds
- V1 and V2, described in 14.5

G2 failed on the first smoke run, with a 99th percentile time error over 1 ms. Tests on four sweeps (`labs/ch14/diag_g2.py`) found the four causes listed in 14.6, the model was rebuilt, and on the full sequence it scores 0.009° and 0.108 ms against the unchanged criterion. The other checks passed at the first full run. D0 recovers the wall to $5 \times 10^{-15}$ m, against 0.45 m for one pose per sweep, G1 matches Chapter 11's counts exactly, and D2 gives 4.5 mm with per-return closer on 99.7 % of clouds. All six had passed on the smoke run, 20 sweeps, 10 VILENS clouds and 200 resamples, before the full run started.

`tests/test_ch14.py` holds D0's known answer, a check that constant velocity is exact when the rates are constant, and a check that more bins never give more error.

## Run it yourself

```bash
SPIRES_ROOT=<dataset root> python -W error -m labs.ch14.deskew runs/ch14/deskew --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch14.deskew runs/ch14/deskew
python labs/ch14/chart.py runs/ch14
```

The full run took 27 min on the course's compute server with 16 processes. Peak memory was 5.8 GB in the main process and 4.1 GB in the largest worker. The records of the published run are in `results/ch14/`. Values to compare:

| File and key | Value |
|---|---|
| `deskew/full/decision.json`, `chosen` | point |
| `deskew/full/deskew.json`, `D2.point_median_mm` | 4.504 |
| `deskew/full/deskew.json`, `G2.dt_p99_ms` | 0.108 |
| `deskew/full/deskew.json`, `V1.z` | 23.39 |

## Exercises

1. With 10 bins, what is the largest time error of a return, and how far can a return at 20 m move at the walk's median speed and turning rate?
   *Answer: $\delta t \le 100/(2 \cdot 10) = 5$ ms, and $(1.22 + 0.31 \cdot 20) \times 0.005 = 3.7$ cm. The table's median at 10–20 m is 8.7 mm: most returns are nearer their bin's centre than the bound allows, and the motion is often slower than the median*
2. In the displacement table at 1–5 m, by what factor does the median fall from 2 to 5 bins, and from 5 to 10? What does the bound predict?
   *Answer: 17.4 to 6.6 mm is a factor of 2.6, and 6.6 to 3.4 mm a factor of 1.9. The bound scales as $1/K$, which predicts 2.5 and 2*
3. How far can a 50 ms time error move a return at 10 m, at the median speed and turning rate?
   *Answer: $(1.22 + 0.31 \cdot 10) \times 0.05 = 0.22$ m when translation and rotation add, four times the 5 cm threshold. The late control's precision falls furthest at long range, from 0.747 at 1–5 m to 0.199 at 40–60 m*
4. `sweep_grid()` returns, for each of the 64 × 600 firing slots, a time, an origin, a beam direction, a return count, and a range and a point for each of two echoes, all as float64 or int64. How large is one sweep's grid?
   *Answer: $1 + 3 + 3 + 1 + 2 + 6 = 16$ values of 8 bytes per slot, so $38{,}400 \times 128$ bytes = 4.9 MB*
5. Change `world()` so that constant velocity takes its velocity from the poses of the two previous sweeps, as KISS-ICP does, and rerun the displacement measure on the smoke sweeps. Is the error larger or smaller than the lab's version?
   *Expected: larger, since the lab's version knows the pose at both ends of the sweep and the KISS-ICP version extrapolates from the past. The course has not run this*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Zhang, J. and Singh, S. (2014). LOAM: Lidar odometry and mapping in real-time. *Robotics: Science and Systems*. [doi:10.15607/RSS.2014.X.007](https://doi.org/10.15607/RSS.2014.X.007). Motion compensation of a spinning LiDAR. [P]
- Vizzo, I., Guadagnino, T., Mersch, B., Wiesmann, L., Behley, J. and Stachniss, C. (2023). KISS-ICP: in defense of point-to-point ICP. *IEEE Robotics and Automation Letters* 8(2), 1029–1036. [doi:10.1109/LRA.2023.3236571](https://doi.org/10.1109/LRA.2023.3236571). Constant-velocity de-skewing. [P]. The lab implements a variant that takes both end poses from the reference trajectory
- Xu, W. and Zhang, F. (2021). FAST-LIO: a fast, robust LiDAR-inertial odometry package by tightly-coupled iterated Kalman filter. *IEEE Robotics and Automation Letters* 6(2), 3317–3324. [doi:10.1109/LRA.2021.3064227](https://doi.org/10.1109/LRA.2021.3064227). The first version of the backward propagation. [P]
- Xu, W., Cai, Y., He, D., Lin, J. and Zhang, F. (2022). FAST-LIO2: fast direct LiDAR-inertial odometry. *IEEE Transactions on Robotics* 38(4), 2053–2073. [doi:10.1109/TRO.2022.3141876](https://doi.org/10.1109/TRO.2022.3141876). De-skewing by back-propagating IMU motion. [P]
- Wisth, D., Camurri, M. and Fallon, M. (2023). VILENS: visual, inertial, LiDAR and leg odometry for all-terrain legged robots. *IEEE Transactions on Robotics* 39(1), 309–326. [doi:10.1109/TRO.2022.3193788](https://doi.org/10.1109/TRO.2022.3193788). Source of the de-skewed clouds used in 14.4. [R]
- Tao, Y. et al. (2025). The Oxford Spires Dataset. *International Journal of Robotics Research*. [doi:10.1177/02783649251369905](https://doi.org/10.1177/02783649251369905). [P]

## State of this chapter

| Item | Status |
|---|---|
| 14.1–14.6 | written |
| Lab | all six checks pass. G2 failed once and was fixed by a cause found by test, with its criterion unchanged |
| Decision | per-return, by both measures on the full sequence. In the smoke run the consecutive-sweep measure picked 10 bins, and the written rule gave per-return |
| Figure | no before-and-after rendering: Figure 1.3 shows the same correction on one sweep |
| Exercises | answers checked by hand |
| Re-run from a clean clone of commit `de6d64f` | smoke and full outputs byte-identical; 62 tests pass |
