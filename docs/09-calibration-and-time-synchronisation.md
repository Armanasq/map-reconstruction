# 9. Calibration and time synchronisation of a sensor rig

Chapters 4, 7 and 8 each took one transform or one set of intrinsics from a file and used it. This chapter asks whether the files are right. It does not recalibrate the rig, which would need the calibration target and the recordings made with it. The test here is cheaper: put the LiDAR returns into the camera images and see whether the edges meet.

## 9.1 What an extrinsic calibration estimates

An extrinsic calibration is one rigid transform per pair of sensors: three angles and three offsets. The Spires rig has five frames that matter to this course:

| Frame | Where it comes from | Used in |
|---|---|---|
| base $B$ | the frame of the reference trajectory | every chapter |
| LiDAR $L$ | `T_base_lidar` of the official `sensor.yaml`: 180° about $z$, 12.4 cm up | Chapter 4 |
| cameras $C_0, C_1, C_2$ | `T_cam_lidar` for each camera, same file | this chapter |
| IMU $I$ | `T_cam0_imu`, same file, chained through $C_0$ and $L$ | Chapter 8 |

The per-camera intrinsics files say they were "Created by Kalibr and DiffCal using joined-camchain.yaml". Kalibr estimates camera–camera and camera–IMU transforms from images of a calibration target, with the IMU motion modelled as a continuous-time spline (Furgale et al., 2013). The camera–LiDAR transforms come from a second tool, DiffCal (Fu et al., 2023). The dataset paper (Section 4.4) says the three cameras were calibrated against the LiDAR as one bundle, with the camera–camera extrinsics from Kalibr held fixed, so the rig as a whole has a single LiDAR transform. It states no accuracy for it. Kalibr's camera–camera residuals are given: a mean of 0.22 to 0.23 px (Table 2).

The rotations in the file should place the cameras where their labels say. Chained into the base frame, the optical axes point along $(1.00, -0.01, -0.01)$ for `cam_front`, $(0.01, 1.00, 0.00)$ for `cam_left` and $(0.00, -1.00, 0.00)$ for `cam_right`, with $x$ forward and $y$ to the left. All three cameras sit 4.4 cm above the base origin. Those values are a check on the reading of the file, not on the calibration.

A calibration can be wrong in ways that small numbers hide. A rotation error of $\delta$ moves a point at range $r$ by $r\delta$; a translation error $t$ moves it by $t$ at every range, and so turns its direction by $t/r$. Angles dominate far away, offsets close by. Section 9.3 uses that difference as a test.

## 9.2 Time offsets

Every sensor stamps its data with its own clock, at its own moment in the measurement. A camera may stamp the start of the exposure, its middle, or the moment the frame reached the computer. On a moving rig an offset $\delta t$ between two clocks is a motion error:

$$\delta\theta = \omega\,\delta t, \qquad \delta p = v\,\delta t.$$

On this sequence the rig turns at a median 0.3 rad/s, measured at the 360 images of the lab, and walks at a median 1.2 m/s (Chapter 8). An offset of 10 ms is then 3 mrad of rotation, 2 px at the centre of these cameras, plus 1.2 cm of position. During a fast turn, 2 rad/s, the same 10 ms is 14 px.

The dataset paper (Section 3.1) describes the clocks. The cameras and the IMU are hardware-synchronised, and each image is stamped at the middle of its exposure. The LiDAR is not triggered; its clock and the host's are tied by the Precision Time Protocol, to "sub-microsecond accuracy". Chapter 8 found the IMU and the trajectory 1 ms apart, the resolution of its search. The camera is the clock left to check.

## 9.3 Checking a calibration with the data

Three checks use the data itself:

- Projecting LiDAR into images, and comparing edges. A depth discontinuity in the scan should fall on an edge in the image
- Map sharpness. The same wall seen from many poses should stay thin. Chapter 4 tried this for the LiDAR-to-base transform: a 0.25° yaw error moved the median distance to the survey from 2.1 to 2.16 cm, too little to see
- Agreement between independent calibrations, as Chapter 7 did for the intrinsics

The lab takes the first. For each image it gathers the returns within 0.05 s of the image time, de-skews each with the pose at its own timestamp, and moves them into the camera with the pose at the image time. Only returns at a depth edge are kept: within a ring, a return whose neighbour is farther by more than 30 cm or 10 % of the range. The image gives Canny edges and the distance to the nearest edge at each pixel. The score of an image is the mean of that distance at the projected returns, capped at 15 px.

Then the published calibration is disturbed, one axis at a time: the camera is turned by up to 1° about its $x$ (pitch), $y$ (yaw) and $z$ (roll, about the optical axis) axes, and the image time is shifted by up to 60 ms. If the calibration is right, each scan is lowest at zero. The lab used 120 images per camera, spread over the sequence. Images with fewer than 50 edge returns in view were dropped.

<figure class="plate">
<img src="../assets/ch09/roofline.webp" alt="Two enlarged crops of the same roof line seen by the left camera, with every LiDAR return of that moment drawn as a dot. On the left, with the published calibration, the top row of dots runs along the eave. On the right, with the camera turned 1 degree about its optical axis, the same row slopes and climbs onto the slates at the right-hand end." loading="lazy">
<figcaption><b>Figure 9.1.</b> All returns within 0.05 s of one cam1 image, coloured by range (yellow far), drawn on a crop of the image enlarged three times. Left: the published calibration. Right: the camera turned 1° about its optical axis. Code: <code>labs/ch09/figure.py</code>.</figcaption>
</figure>

### The checks

Four checks were written before the full run:

- **P0**, the instrument: with the published calibration, the score is below half the mean of the distance map over the whole image, on every camera
- **P1**, answerability: turning the camera by 1° either way raises the score by more than three bootstrap standard errors, on every axis and camera
- **P2**, rotation: every scan's minimum lies within 0.25° of the published value, about 3 px at the image centre
- **P3**, time: every camera's time scan is lowest within 10 ms of the image timestamp

P0 failed in the smoke run, on all three cameras, and still fails:

<!-- generated:score-table -->
| Camera | images used | edge returns per image | score | local null | below local null | image mean |
|---|---:|---:|---:|---:|---:|---:|
| front (cam0) | 108 of 120 | 322 | 6.26 px | 6.88 px | 87 | 10.44 px |
| left (cam1) | 95 of 120 | 149 | 8.06 px | 8.42 px | 65 | 10.26 px |
| right (cam2) | 109 of 120 | 485 | 6.29 px | 7.04 px | 94 | 9.90 px |
<!-- /generated:score-table -->

The test of its cause is in `labs/ch09/diag_p0.py`. The projection is not grossly wrong: returns end at roof lines and building corners (Figure 9.1), and turning the camera by 3° raised the score on all 11 smoke images that had edge returns. The null was the problem. The image-wide mean counts sky and lawn, where the nearest edge is far. The returns land on brick walls, which have edges everywhere. The mean of the distance map within 25 px of the projected returns, the local null above, is a fairer comparison, and the score is below it on 246 of 312 images. Below by less than a pixel, though. A brick wall is a poor place to tell aligned edges from any edges, and the information in this check comes from the scans, not from the absolute score.

P1 passed. A 1° turn raised the score by 0.11 to 0.77 px, at least three standard errors on every axis. Roll was the weakest axis. That is expected, since a roll moves a point in proportion to its distance from the image centre and does nothing at the centre.

### Time

<figure class="plate">
<!-- generated:fig9-2-chart -->
<svg class="chart" viewBox="0 0 640 300" role="img" aria-labelledby="f92t f92d">
<title id="f92t">Edge distance against a shift of the image timestamps</title>
<desc id="f92d">front (cam0): 6.26 px at +2 ms, 7.07 px at -60 ms and 6.83 px at +60 ms. left (cam1): 8.05 px at -2 ms, 8.61 px at -60 ms and 8.64 px at +60 ms. right (cam2): 6.29 px at +2 ms, 6.98 px at -60 ms and 7.01 px at +60 ms. Values in the table below.</desc>
<line class="grid" x1="56" x2="510" y1="256.0" y2="256.0"/><text class="tick" x="50" y="260.0" text-anchor="end">6</text>
<line class="grid" x1="56" x2="510" y1="216.3" y2="216.3"/><text class="tick" x="50" y="220.3" text-anchor="end">6.5</text>
<line class="grid" x1="56" x2="510" y1="176.7" y2="176.7"/><text class="tick" x="50" y="180.7" text-anchor="end">7</text>
<line class="grid" x1="56" x2="510" y1="137.0" y2="137.0"/><text class="tick" x="50" y="141.0" text-anchor="end">7.5</text>
<line class="grid" x1="56" x2="510" y1="97.3" y2="97.3"/><text class="tick" x="50" y="101.3" text-anchor="end">8</text>
<line class="grid" x1="56" x2="510" y1="57.7" y2="57.7"/><text class="tick" x="50" y="61.7" text-anchor="end">8.5</text>
<line class="grid" x1="56" x2="510" y1="18.0" y2="18.0"/><text class="tick" x="50" y="22.0" text-anchor="end">9</text>
<text class="tick" x="56.0" y="272" text-anchor="middle">-60 ms</text>
<text class="tick" x="131.7" y="272" text-anchor="middle">-40 ms</text>
<text class="tick" x="207.3" y="272" text-anchor="middle">-20 ms</text>
<text class="tick" x="283.0" y="272" text-anchor="middle">0</text>
<text class="tick" x="358.7" y="272" text-anchor="middle">+20 ms</text>
<text class="tick" x="434.3" y="272" text-anchor="middle">+40 ms</text>
<text class="tick" x="510.0" y="272" text-anchor="middle">+60 ms</text>
<text class="tick" x="283.0" y="294" text-anchor="middle">shift of the image timestamp</text>
<text class="tick" x="56" y="12">px</text>
<polyline class="line s1" points="56.0,171.4 63.6,172.7 71.1,173.7 78.7,175.3 86.3,177.0 93.8,178.9 101.4,180.7 109.0,182.7 116.5,184.6 124.1,186.9 131.7,189.1 139.2,190.9 146.8,193.4 154.4,195.7 161.9,198.4 169.5,201.0 177.1,203.4 184.6,205.9 192.2,209.0 199.8,212.1 207.3,215.3 214.9,218.7 222.5,221.7 230.0,224.3 237.6,226.9 245.2,229.5 252.7,231.3 260.3,233.1 267.9,234.3 275.4,235.4 283.0,235.4 290.6,235.7 298.1,234.5 305.7,233.7 313.3,232.5 320.8,230.9 328.4,229.4 336.0,228.2 343.5,226.7 351.1,224.7 358.7,222.8 366.2,220.6 373.8,218.6 381.4,216.6 388.9,214.5 396.5,212.6 404.1,210.8 411.6,208.6 419.2,206.8 426.8,205.0 434.3,203.1 441.9,201.3 449.5,199.7 457.0,198.4 464.6,196.7 472.2,195.4 479.7,194.2 487.3,193.6 494.9,192.5 502.4,191.6 510.0,190.3"/>
<circle class="dot s1" cx="56.0" cy="171.4" r="4"><title>front (cam0), -60 ms: 7.07 px</title></circle>
<circle class="dot s1" cx="93.8" cy="178.9" r="4"><title>front (cam0), -50 ms: 6.97 px</title></circle>
<circle class="dot s1" cx="131.7" cy="189.1" r="4"><title>front (cam0), -40 ms: 6.84 px</title></circle>
<circle class="dot s1" cx="169.5" cy="201.0" r="4"><title>front (cam0), -30 ms: 6.69 px</title></circle>
<circle class="dot s1" cx="207.3" cy="215.3" r="4"><title>front (cam0), -20 ms: 6.51 px</title></circle>
<circle class="dot s1" cx="245.2" cy="229.5" r="4"><title>front (cam0), -10 ms: 6.33 px</title></circle>
<circle class="dot s1" cx="283.0" cy="235.4" r="4"><title>front (cam0), +0 ms: 6.26 px</title></circle>
<circle class="dot s1" cx="320.8" cy="230.9" r="4"><title>front (cam0), +10 ms: 6.32 px</title></circle>
<circle class="dot s1" cx="358.7" cy="222.8" r="4"><title>front (cam0), +20 ms: 6.42 px</title></circle>
<circle class="dot s1" cx="396.5" cy="212.6" r="4"><title>front (cam0), +30 ms: 6.55 px</title></circle>
<circle class="dot s1" cx="434.3" cy="203.1" r="4"><title>front (cam0), +40 ms: 6.67 px</title></circle>
<circle class="dot s1" cx="472.2" cy="195.4" r="4"><title>front (cam0), +50 ms: 6.76 px</title></circle>
<circle class="dot s1" cx="510.0" cy="190.3" r="4"><title>front (cam0), +60 ms: 6.83 px</title></circle>
<polyline class="line s2" points="56.0,49.1 63.6,50.3 71.1,51.8 78.7,52.9 86.3,54.0 93.8,54.8 101.4,55.8 109.0,56.9 116.5,58.0 124.1,59.0 131.7,59.9 139.2,60.9 146.8,62.1 154.4,63.1 161.9,64.4 169.5,65.8 177.1,67.6 184.6,69.6 192.2,72.0 199.8,74.5 207.3,76.8 214.9,79.4 222.5,81.9 230.0,84.1 237.6,86.1 245.2,88.0 252.7,89.6 260.3,91.3 267.9,92.2 275.4,93.0 283.0,92.9 290.6,92.6 298.1,91.9 305.7,90.5 313.3,88.6 320.8,86.5 328.4,84.3 336.0,82.0 343.5,79.7 351.1,77.2 358.7,75.2 366.2,72.5 373.8,70.2 381.4,67.7 388.9,65.6 396.5,63.5 404.1,61.6 411.6,60.1 419.2,58.4 426.8,57.1 434.3,55.9 441.9,54.0 449.5,52.9 457.0,51.9 464.6,50.8 472.2,49.6 479.7,48.9 487.3,48.2 494.9,47.6 502.4,47.5 510.0,47.0"/>
<circle class="dot s2" cx="56.0" cy="49.1" r="4"><title>left (cam1), -60 ms: 8.61 px</title></circle>
<circle class="dot s2" cx="93.8" cy="54.8" r="4"><title>left (cam1), -50 ms: 8.54 px</title></circle>
<circle class="dot s2" cx="131.7" cy="59.9" r="4"><title>left (cam1), -40 ms: 8.47 px</title></circle>
<circle class="dot s2" cx="169.5" cy="65.8" r="4"><title>left (cam1), -30 ms: 8.40 px</title></circle>
<circle class="dot s2" cx="207.3" cy="76.8" r="4"><title>left (cam1), -20 ms: 8.26 px</title></circle>
<circle class="dot s2" cx="245.2" cy="88.0" r="4"><title>left (cam1), -10 ms: 8.12 px</title></circle>
<circle class="dot s2" cx="283.0" cy="92.9" r="4"><title>left (cam1), +0 ms: 8.06 px</title></circle>
<circle class="dot s2" cx="320.8" cy="86.5" r="4"><title>left (cam1), +10 ms: 8.14 px</title></circle>
<circle class="dot s2" cx="358.7" cy="75.2" r="4"><title>left (cam1), +20 ms: 8.28 px</title></circle>
<circle class="dot s2" cx="396.5" cy="63.5" r="4"><title>left (cam1), +30 ms: 8.43 px</title></circle>
<circle class="dot s2" cx="434.3" cy="55.9" r="4"><title>left (cam1), +40 ms: 8.52 px</title></circle>
<circle class="dot s2" cx="472.2" cy="49.6" r="4"><title>left (cam1), +50 ms: 8.60 px</title></circle>
<circle class="dot s2" cx="510.0" cy="47.0" r="4"><title>left (cam1), +60 ms: 8.64 px</title></circle>
<polyline class="line s3" points="56.0,178.1 63.6,179.0 71.1,179.7 78.7,180.6 86.3,181.8 93.8,182.8 101.4,183.8 109.0,185.1 116.5,186.4 124.1,187.9 131.7,189.1 139.2,190.7 146.8,192.3 154.4,194.0 161.9,196.0 169.5,198.2 177.1,200.3 184.6,202.6 192.2,204.8 199.8,207.3 207.3,209.9 214.9,212.3 222.5,215.1 230.0,217.9 237.6,220.7 245.2,223.6 252.7,226.1 260.3,228.5 267.9,230.6 275.4,231.9 283.0,232.8 290.6,232.9 298.1,232.5 305.7,231.4 313.3,229.5 320.8,227.6 328.4,225.5 336.0,223.1 343.5,220.4 351.1,217.9 358.7,215.1 366.2,212.7 373.8,210.4 381.4,207.7 388.9,205.2 396.5,202.9 404.1,200.5 411.6,198.3 419.2,196.1 426.8,193.8 434.3,191.9 441.9,190.2 449.5,188.6 457.0,186.7 464.6,185.2 472.2,183.4 479.7,181.9 487.3,179.9 494.9,178.5 502.4,177.2 510.0,176.2"/>
<circle class="dot s3" cx="56.0" cy="178.1" r="4"><title>right (cam2), -60 ms: 6.98 px</title></circle>
<circle class="dot s3" cx="93.8" cy="182.8" r="4"><title>right (cam2), -50 ms: 6.92 px</title></circle>
<circle class="dot s3" cx="131.7" cy="189.1" r="4"><title>right (cam2), -40 ms: 6.84 px</title></circle>
<circle class="dot s3" cx="169.5" cy="198.2" r="4"><title>right (cam2), -30 ms: 6.73 px</title></circle>
<circle class="dot s3" cx="207.3" cy="209.9" r="4"><title>right (cam2), -20 ms: 6.58 px</title></circle>
<circle class="dot s3" cx="245.2" cy="223.6" r="4"><title>right (cam2), -10 ms: 6.41 px</title></circle>
<circle class="dot s3" cx="283.0" cy="232.8" r="4"><title>right (cam2), +0 ms: 6.29 px</title></circle>
<circle class="dot s3" cx="320.8" cy="227.6" r="4"><title>right (cam2), +10 ms: 6.36 px</title></circle>
<circle class="dot s3" cx="358.7" cy="215.1" r="4"><title>right (cam2), +20 ms: 6.52 px</title></circle>
<circle class="dot s3" cx="396.5" cy="202.9" r="4"><title>right (cam2), +30 ms: 6.67 px</title></circle>
<circle class="dot s3" cx="434.3" cy="191.9" r="4"><title>right (cam2), +40 ms: 6.81 px</title></circle>
<circle class="dot s3" cx="472.2" cy="183.4" r="4"><title>right (cam2), +50 ms: 6.92 px</title></circle>
<circle class="dot s3" cx="510.0" cy="176.2" r="4"><title>right (cam2), +60 ms: 7.01 px</title></circle>
<line class="line s2" x1="518" x2="532" y1="47.0" y2="47.0"/><text class="lab" x="538" y="51.0">left (cam1)</text>
<line class="line s3" x1="518" x2="532" y1="176.2" y2="176.2"/><text class="lab" x="538" y="180.2">right (cam2)</text>
<line class="line s1" x1="518" x2="532" y1="190.3" y2="190.3"/><text class="lab" x="538" y="194.3">front (cam0)</text>
</svg>
<!-- /generated:fig9-2-chart -->
<figcaption><b>Figure 9.2.</b> Mean edge distance of 95 to 109 images per camera against a shift of the camera's timestamp, from −60 to +60 ms. Code: <code>labs/ch09/project.py</code>, <code>chart.py</code>.</figcaption>
</figure>

<!-- generated:fig9-2-table -->
| Shift | front (cam0) | left (cam1) | right (cam2) |
|---:|---:|---:|---:|
| -60 ms | 7.07 px | 8.61 px | 6.98 px |
| -40 ms | 6.84 px | 8.47 px | 6.84 px |
| -20 ms | 6.51 px | 8.26 px | 6.58 px |
| -4 ms | 6.27 px | 8.06 px | 6.32 px |
| -2 ms | 6.26 px | 8.05 px | 6.30 px |
| 0 | 6.26 px | 8.06 px | 6.29 px |
| +2 ms | 6.26 px | 8.06 px | 6.29 px |
| +4 ms | 6.27 px | 8.07 px | 6.30 px |
| +20 ms | 6.42 px | 8.28 px | 6.52 px |
| +40 ms | 6.67 px | 8.52 px | 6.81 px |
| +60 ms | 6.83 px | 8.64 px | 7.01 px |
<!-- /generated:fig9-2-table -->

P3 passed. All three cameras are lowest within 2 ms of their timestamps, and the 95 % intervals are ±2 ms, a single step of the scan. The cameras, the LiDAR and the trajectory share one clock to about the resolution of the test. For mapping at walking pace that settles the question: 2 ms at 0.3 rad/s is 0.4 px.

### Rotation

**P2 failed**, on one axis of one camera. The minima, with their 95 % bootstrap intervals:

<!-- generated:minima-table -->
| Camera | axis | all returns | nearer than 6 m | 6 m and beyond |
|---|---|---:|---:|---:|
| front (cam0) | x, pitch | -0.25° [-0.35, -0.05] | -0.15° [-0.40, -0.05] | -0.05° [-0.35, +0.15] |
| front (cam0) | y, yaw | +0.15° [+0.10, +0.20] | +0.10° [+0.00, +0.15] | +0.15° [+0.10, +0.20] |
| front (cam0) | z, roll | +0.15° [+0.05, +0.35] | +0.00° [-0.15, +0.35] | +0.15° [+0.05, +0.35] |
| left (cam1) | x, pitch | -0.15° [-0.35, +0.00] | -0.15° [-0.35, +0.10] | -0.25° [-0.45, +0.05] |
| left (cam1) | y, yaw | +0.15° [+0.05, +0.15] | +0.00° [-0.10, +0.05] | +0.15° [+0.15, +0.25] |
| left (cam1) | z, roll | +0.30° [+0.10, +0.40] | +0.20° [+0.05, +0.45] | +0.45° [+0.35, +0.80] |
| right (cam2) | x, pitch | -0.15° [-0.35, -0.10] | -0.15° [-0.30, +0.00] | -0.15° [-0.25, -0.05] |
| right (cam2) | y, yaw | +0.15° [+0.10, +0.15] | +0.10° [+0.05, +0.10] | +0.15° [+0.10, +0.25] |
| right (cam2) | z, roll | +0.15° [+0.00, +0.35] | +0.15° [+0.00, +0.25] | +0.30° [-0.05, +0.55] |
<!-- /generated:minima-table -->

cam1's roll minimum is at +0.30°, outside the 0.25° allowed. The other eight are within it, but they are not zero either: every camera prefers a pitch of −0.15° to −0.25° and a yaw of +0.15°, and most intervals exclude zero.

Three causes were tested.

1. **One rotation of the whole camera rig against the LiDAR.** A single rotation, fitted to the nine minima, leaves residuals of 0.20° on cam1's pitch and 0.28° on cam2's roll, beyond their intervals. Three cameras facing front, left and right cannot all pitch down and all roll the same way under one rotation of the rig. Rejected.
2. **A translation error.** It would turn near returns more than far ones. The returns were split at 6 m and scanned again (`labs/ch09/diag_p2.py`, middle and right columns above). Where the near and far minima differ, on cam1's yaw and roll, the far returns need the larger correction, the opposite of what a translation does. cam1's roll is 0.20° near and 0.45° far. Rejected.
3. **The intrinsics.** Chapter 7 found Kalibr and COLMAP disagreeing on cam1's and cam2's principal points by 2.9 and 5.7 px, and warned that a principal-point error can hide in the extrinsic rotation. The scans were repeated with COLMAP's intrinsics:

<!-- generated:colmap-table -->
| Camera | axis | Kalibr, 6 m and beyond | COLMAP, nearer than 6 m | COLMAP, 6 m and beyond |
|---|---|---:|---:|---:|
| front (cam0) | x, pitch | -0.05° [-0.35, +0.15] | -0.40° [-0.50, -0.10] | +0.00° [-0.40, +0.10] |
| front (cam0) | y, yaw | +0.15° [+0.10, +0.20] | +0.00° [-0.05, +0.10] | +0.05° [+0.05, +0.15] |
| front (cam0) | z, roll | +0.15° [+0.05, +0.35] | +0.05° [-0.15, +0.25] | +0.10° [-0.05, +0.25] |
| left (cam1) | x, pitch | -0.25° [-0.45, +0.05] | -0.45° [-0.50, -0.15] | -0.40° [-0.70, -0.25] |
| left (cam1) | y, yaw | +0.15° [+0.15, +0.25] | -0.10° [-0.15, -0.05] | +0.05° [-0.05, +0.15] |
| left (cam1) | z, roll | +0.45° [+0.35, +0.80] | +0.15° [+0.00, +0.50] | +0.40° [+0.15, +0.90] |
| right (cam2) | x, pitch | -0.15° [-0.25, -0.05] | +0.00° [-0.10, +0.30] | +0.00° [-0.20, +0.15] |
| right (cam2) | y, yaw | +0.15° [+0.10, +0.25] | -0.45° [-0.45, -0.40] | -0.30° [-0.40, -0.30] |
| right (cam2) | z, roll | +0.30° [-0.05, +0.55] | -0.10° [-0.30, +0.20] | -0.25° [-0.35, -0.10] |
<!-- /generated:colmap-table -->

With COLMAP's intrinsics, cam2's yaw minima move from +0.10° and +0.15° (near and far) to −0.45° and −0.30°, a shift of about the 0.47° that its 5.7 px of principal point corresponds to. Pitch and yaw therefore cannot be checked independently of the intrinsics, and the consistent +0.15° yaw of the Kalibr run is at most a statement about Kalibr's pair of intrinsics and extrinsics. Roll does not depend on the principal point. cam1's roll stays at +0.15° near and +0.40° far with COLMAP's intrinsics.

The remaining explanation is a roll of about 0.3° in cam1's published camera–LiDAR rotation. Since DiffCal fitted one transform for the whole rig, such an error would sit in Kalibr's cam1-to-cam0 extrinsic rather than in DiffCal's result. Nothing above confirms it independently, and the larger value far away is not explained. P2 stays failed as written, and later chapters keep the published calibration. A roll of 0.3° moves a point 600 px from the image centre by 3 px.

## 9.4 When to trust a published calibration

A published calibration comes with no error bars, and this rig's does not. The evidence from four chapters:

| Chapter | What was compared | Outcome |
|---|---|---|
| 4 | LiDAR-to-base yaw, via map sharpness against the survey | insensitive below about 1° |
| 7 | Kalibr's intrinsics against COLMAP's self-calibration | principal points 2.9 and 5.7 px apart on cam1 and cam2 |
| 8 | the IMU's rotation, fitted to the gyroscope, against the calibration chain | 0.91° apart |
| 9 | camera–LiDAR rotations, by edge alignment | cam1 roll 0.3°; pitch and yaw tied to the intrinsics; time within 2 ms |

None of these is a recalibration. Each is a check that could have failed silently if it had not been run. Three of the four found disagreements between 0.2° and 0.9°. For a map built at walking pace with these sensors, 0.3° is 2.6 cm at 5 m, about twice the LiDAR's range noise of 1.2 cm (Chapter 6), and 10 cm at 20 m.

A practical rule follows from the scans: test a calibration against an independent one on the axes where they are separable, and say which axes are not. Here the time and the roll were separable from the intrinsics. Pitch and yaw were not.

## Run it yourself

The main lab reads 360 images from `raw/images.zip` and the three nearest sweeps for each. It took 2.4 minutes on the course's compute server, and each diagnostic about as long.

```bash
SPIRES_ROOT=<dataset root> python -W error -m labs.ch09.project runs/ch09/project --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch09.project runs/ch09/project
SPIRES_ROOT=<dataset root> python -W error -m labs.ch09.diag_p0 runs/ch09/diag_p0
SPIRES_ROOT=<dataset root> python -W error -m labs.ch09.diag_p2 runs/ch09/diag_p2
SPIRES_ROOT=<dataset root> python -W error -m labs.ch09.diag_p2 runs/ch09/diag_p2 --colmap
SPIRES_ROOT=<dataset root> python -W error -m labs.ch09.figure docs/assets/ch09/roofline.webp
python labs/ch09/chart.py runs/ch09
```

The main lab ends with `"PASS": false`: P0 and P2 fail, P1 and P3 pass. The records of the published run are in `results/ch09/`. Values to compare:

| File and key | Value |
|---|---|
| `project/full/project.json`, `cameras.cam1.z.best` | 0.3 |
| `project/full/project.json`, `cameras.cam1.t.best` | −0.002 |
| `project/full/project.json`, `cameras.cam2.P0.score_px` | 6.2926 |

## Exercises

1. **Pixels per degree.** At the centre of a camera with $f = 698$ px, how many pixels is 0.25°?
   *Answer: $698 \times 0.25\pi/180 = 3.0$ px*
2. **Roll at the edge.** A roll of 0.3° about the optical axis. How far does it move a point 600 px from the principal point, and one at the centre?
   *Answer: $600 \times 0.3\pi/180 = 3.1$ px; zero*
3. **The worst case for timing.** During a turn of 2 rad/s, what time offset moves the image by one pixel at the centre?
   *Answer: $1/(698 \times 2) = 0.7$ ms*
4. **Telling rotation from translation.** A camera's extrinsic has a vertical offset error of 2 cm. What pitch does an edge scan find for returns at 3 m, and at 15 m?
   *Answer: $0.02/3 = 6.7$ mrad, 0.38°; $0.02/15$, 0.08°. A rotation error would give the same angle at both*
5. **Why the three cameras help.** A rotation of the whole rig about its vertical axis by 0.15°. What does each camera's scan show?
   *Answer: a yaw of 0.15° in all three, about their own $y$ axes, which all point down. A rotation of the rig about its forward axis would roll the front camera and pitch the side cameras, in opposite directions*
6. **The null.** Why does a score below the image-wide mean prove little about alignment, and what null would be better than the local one used here?
   *Answer: returns only land on surfaces, and surfaces have more edges than sky. One better null keeps the texture under the returns but breaks their alignment, for example by sliding each image's returns along their own scan lines by a random amount*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Furgale, P., Rehder, J. and Siegwart, R. (2013). Unified temporal and spatial calibration for multi-sensor systems. *IEEE/RSJ International Conference on Intelligent Robots and Systems*, 1280–1286. Kalibr. [P]
- Fu, L. F. T., Chebrolu, N. and Fallon, M. (2023). Extrinsic calibration of camera to LIDAR using a differentiable checkerboard model. *IEEE/RSJ International Conference on Intelligent Robots and Systems*, 1825–1831. DiffCal. [P]
- Levinson, J. and Thrun, S. (2013). Automatic online calibration of cameras and lasers. *Robotics: Science and Systems*. Edge alignment between LiDAR depth discontinuities and image edges, scored over perturbations of the calibration. [I], in a simpler form
- Canny, J. (1986). A computational approach to edge detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 8(6), 679–698. [I], through scikit-image
- Tao, Y. et al. (2025). The Oxford Spires Dataset: benchmarking large-scale LiDAR-visual localisation, reconstruction and radiance field methods. *International Journal of Robotics Research*. doi:10.1177/02783649251369905. The rig whose calibration is checked here. [P]

## State of this chapter

| Item | Status |
|---|---|
| 9.1 extrinsics | written; the camera axes checked against their labels |
| 9.2 time offsets | written; the camera clock measured in 9.3 |
| 9.3 checking with data | **P0 fails** (null mis-specified, tested); P1 passes; **P2 fails** on cam1 roll (translation, rig rotation and intrinsics tested and rejected; a 0.3° roll of the published extrinsic remains, unconfirmed); P3 passes |
| 9.4 when to trust | written, from Chapters 4, 7, 8 and 9 |
| Exercises | answers checked by hand |
| Re-run from a clean clone of commit `4ef6466` | all result files and the figure byte-identical (`diag_p2.json` gains its `intrinsics` key, nothing else); 51 tests pass |
