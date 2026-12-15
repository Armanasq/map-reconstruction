# 7. Cameras

The rig carries three cameras, each 1440 × 1080 pixels behind a fisheye lens. Kalibr calibrated them before the recording. COLMAP, run by the dataset's authors on the images of Keble College 04, estimated the same intrinsics again from the scene. This chapter builds the camera model, undistorts the images with it, and compares the two calibrations. They agree on how the lens bends rays. They disagree by up to 5.7 px on where the optical axis meets the sensor, which fails the check written for them.

An attempt to referee the disagreement with straight edges of buildings is also here, and it did not work. The method could not resolve what it was asked to, and that could have been known before it was run.

## 7.1 The pinhole model

A pinhole camera sends the point $(X, Y, Z)$ of its own frame, $Z$ along the optical axis, to the pixel

$$u = f_x \frac{X}{Z} + c_x, \qquad v = f_y \frac{Y}{Z} + c_y .$$

The focal lengths $f_x, f_y$ are in pixels. The principal point $(c_x, c_y)$ is where the optical axis meets the image, near but rarely at the centre. Together they form the intrinsic matrix $K$. A pixel defines a ray, not a point. Depth is what the rest of the course spends its effort recovering.

A ray at angle $\theta$ from the axis lands at $r = f\tan\theta$ from the principal point. At 60° that is 1,209 px for this camera's focal length of 698 px, already outside the image. A pinhole cannot show a wide field.

## 7.2 Lens distortion and fisheye models

For narrow lenses, distortion is a small correction to the pinhole: a polynomial in $r^2$ for radial distortion and two terms for a lens tilted against the sensor (Brown 1971). That model is the default in OpenCV and in most calibration tools.

A fisheye lens is designed to be far from a pinhole. The **equidistant** model puts the ray at $r = f\theta$, proportional to the angle rather than its tangent. Kannala and Brandt (2006) generalised it with an odd polynomial:

$$\theta_d = \theta\,(1 + k_1\theta^2 + k_2\theta^4 + k_3\theta^6 + k_4\theta^8), \qquad r = f\,\theta_d .$$

This is the model of the Spires calibration files (`distortion_model: equidistant`), of Kalibr's `pinhole-equi` and of COLMAP's `OPENCV_FISHEYE`. With $k_1 = -0.041$ the correction is small, and the lens is close to an ideal equidistant one. At 60° the ray lands at 697 px.

`recon3d/camera.py` implements the model. Projection is the formula above. Going back from a pixel to a ray needs $\theta$ from $\theta_d$, which has no closed form, so `unproject` runs 20 Newton steps. The tests check it against hand-worked values on and off the axis, against the pure equidistant case, and by a round trip over the whole image (agreement within $10^{-8}$ px).

Unprojected, the corners of cam0 are 81° and 83° from the axis. The field is 124° wide and 91° tall. To show the image as a pinhole would, each pixel of a new image is traced back through `project` and sampled from the fisheye image. With a focal length of 0.75 $f$ the result keeps most of the field:

<figure class="plate">
<img src="../assets/ch07/undistort.webp" alt="Left: a fisheye image of a Gothic Revival brick building at Keble College, with the roofline and the steps visibly bowed. Right: the same image undistorted to a pinhole view, in which the roofline, string courses and steps are straight; a white crescent at the bottom edge lies outside the fisheye's field. Orange lines mark the 40 straightest edge chains in both." loading="lazy">
<figcaption><b>Figure 7.1.</b> One image of cam0, raw (left) and undistorted to a pinhole of focal length 0.75 <i>f</i> (right). The 40 straightest edge chains of the image are drawn in orange in both. Code: <code>labs/ch07/lines.py</code>.</figcaption>
</figure>

The building's roofline is bowed in the raw image and straight after undistortion. The steps, at the bottom of the field, show the largest change. The white crescent at the bottom is outside the lens's field.

## 7.3 Shutters, exposure and motion blur

A global shutter exposes every pixel over the same interval. A rolling shutter exposes the rows one after another, so on a moving camera each row sees the scene from a slightly different pose, and straight edges lean. Both kinds are common in robotics. The Spires calibration files have no parameter for the time between rows, so the course treats the images as globally exposed. That is an assumption, and this chapter does not test it.

Exposure time sets the blur. A camera turning at $\omega$ rad/s during an exposure $t_e$ smears a point over about $f\omega t_e$ pixels. For example, 5 ms at 1 rad/s is 3.5 px for this lens. A walking operator turns at rates of that order, and blur of a few pixels softens edges and biases feature positions along the direction of motion. The exposure times of the recording are not in the image files, and this chapter does not estimate them.

## 7.4 Intrinsic calibration and how to judge it

A calibration is usually judged by its reprojection error on the target it was estimated from. That number says how well the model fits its own data. It does not say whether the model is right far from the target, at the edge of the field, or months later.

Two other judgements are available here: a second, independent estimate, and the scene itself.

**Two calibrations.** COLMAP estimates intrinsics while it reconstructs the scene (Schönberger and Frahm 2016). Its `transforms_colmap.json` for this sequence holds one set per camera. Check C2, written before the run, asked that Kalibr and COLMAP send the same rays to pixels within 3 px at the 95th percentile, over a 20 px grid of each image.

<!-- generated:calib-table -->
| Camera | source | $f_x, f_y$ (px) | $c_x, c_y$ (px) | $k_1$ | C2: difference, 95th pct (max), px | with Kalibr's principal point |
|---|---|---:|---:|---:|---:|---:|
| cam0 | Kalibr | 698.17, 698.51 | 712.76, 560.58 | −0.0411 | | |
| | COLMAP | 698.09, 698.07 | 713.59, 559.81 | −0.0437 | **1.47** (5.8) | 0.55 |
| cam1 | Kalibr | 697.49, 696.92 | 719.17, 543.74 | −0.0442 | | |
| | COLMAP | 697.04, 697.17 | 720.40, 541.08 | −0.0397 | **3.85** (14.5) | 1.69 |
| cam2 | Kalibr | 698.46, 699.39 | 708.65, 533.74 | −0.0425 | | |
| | COLMAP | 697.30, 697.56 | 714.36, 534.37 | −0.0422 | **6.15** (15.6) | 0.77 |
<!-- /generated:calib-table -->

C2 passed on cam0 and **failed on cam1 and cam2**. The cause was tested by giving COLMAP's model Kalibr's principal point and nothing else. The differences then fell to 0.55, 1.69 and 0.77 px. The two calibrations agree on the focal lengths to 0.3 % and on the shape of the distortion. They disagree on the principal point, by 2.9 px on cam1 and 5.7 px on cam2.

That matters more than it sounds. A principal point 5.7 px off turns every ray near the centre by $5.7/698$ rad, or 0.47°. At 10 m the turn is 8 cm. A principal-point error also trades off against the rotation between camera and LiDAR, so an extrinsic calibration can absorb it without any warning. Which of the two is right cannot be settled by comparing them. Chapter 9 projects LiDAR returns into the images, which can.

**The scene.** Straight lines in the world project to great circles on the sphere of rays, whatever the lens. A correct calibration turns straight edges back into straight lines, and that is the plumb-line method (Brown 1971; Devernay and Faugeras 2001). The lab finds edge chains in 30 images per camera, at least 150 px long once undistorted, and measures how far each chain's rays lie from their best-fit great circle, in pixels at the image centre.

<!-- generated:straight-table -->
| Camera | chains | raw image, median (px) | undistorted with Kalibr | with COLMAP | colour R/G, median (5th–95th pct) | B/G |
|---|---:|---:|---:|---:|---:|---:|
| cam0 | 213 | 0.492 | 0.398 | 0.399 | 1.038 (1.01–1.08) | 1.091 (1.06–1.14) |
| cam1 | 222 | 0.516 | 0.423 | 0.423 | 0.999 (0.98–1.15) | 1.049 (1.02–1.11) |
| cam2 | 229 | 0.535 | 0.397 | 0.396 | 1.064 (0.98–1.12) | 1.056 (1.02–1.12) |
<!-- /generated:straight-table -->

Undistortion straightens the chains, from a median of 0.49 to 0.40 px on cam0. Kalibr and COLMAP give the same straightness to the third decimal. That is expected, because they differ mainly in the principal point, and a straight line stays nearly straight when its rays are all turned by about the same small angle.

### A check that could not have passed

The original plan used the plumb line as a check on $k_1$. Check C1 moved $k_1$ by −0.03 to +0.03 in steps of 0.005 and required the straightest quarter of the chains to be straightest within 0.005 of Kalibr's value. In the smoke run, with 2 images per camera, the minimum fell at the end of the scan on every camera.

Before the full run, 300 synthetic straight lines were projected through the cam0 model, with 0.3 px of noise and rounded to whole pixels, like real edge pixels. On those lines the scan has its minimum exactly at 0, as it should. The whole curve changes by only 0.025 px across ±0.03, though. A change of 0.005 moves the score by about a thousandth of a pixel, far below the scatter of any percentile over a few hundred real chains. C1 could not resolve its own tolerance, and that was computable from the camera model before any image was opened. C1 was withdrawn and the scan is reported instead.

<figure class="plate">
<!-- generated:fig7-2-chart -->
<svg class="chart" viewBox="0 0 640 290" role="img" aria-labelledby="f72t f72d">
<title id="f72t">Straightness of edges against a change of the first distortion coefficient, cam0</title>
<desc id="f72d">25th percentile of edge straightness in pixels as k1 is moved from minus 0.03 to plus 0.03 around the calibrated value. On 300 synthetic straight lines the curve has its minimum at 0 and changes by about 0.025 px over the whole range. On 213 edge chains from 30 real images it falls steadily towards plus 0.03 and has no minimum inside the range. Values in the table below.</desc>
<line class="grid" x1="56" x2="490" y1="246.0" y2="246.0"/><text class="tick" x="50" y="250.0" text-anchor="end">0.30</text>
<line class="grid" x1="56" x2="490" y1="213.4" y2="213.4"/><text class="tick" x="50" y="217.4" text-anchor="end">0.32</text>
<line class="grid" x1="56" x2="490" y1="180.9" y2="180.9"/><text class="tick" x="50" y="184.9" text-anchor="end">0.34</text>
<line class="grid" x1="56" x2="490" y1="148.3" y2="148.3"/><text class="tick" x="50" y="152.3" text-anchor="end">0.36</text>
<line class="grid" x1="56" x2="490" y1="115.7" y2="115.7"/><text class="tick" x="50" y="119.7" text-anchor="end">0.38</text>
<line class="grid" x1="56" x2="490" y1="83.1" y2="83.1"/><text class="tick" x="50" y="87.1" text-anchor="end">0.40</text>
<line class="grid" x1="56" x2="490" y1="50.6" y2="50.6"/><text class="tick" x="50" y="54.6" text-anchor="end">0.42</text>
<line class="grid" x1="56" x2="490" y1="18.0" y2="18.0"/><text class="tick" x="50" y="22.0" text-anchor="end">0.44</text>
<text class="tick" x="50" y="12" text-anchor="end">px</text>
<text class="tick" x="56.0" y="262" text-anchor="middle">−0.03</text>
<text class="tick" x="128.3" y="262" text-anchor="middle">−0.02</text>
<text class="tick" x="200.7" y="262" text-anchor="middle">−0.01</text>
<text class="tick" x="273.0" y="262" text-anchor="middle">0</text>
<text class="tick" x="345.3" y="262" text-anchor="middle">+0.01</text>
<text class="tick" x="417.7" y="262" text-anchor="middle">+0.02</text>
<text class="tick" x="490.0" y="262" text-anchor="middle">+0.03</text>
<text class="tick" x="273.0" y="284" text-anchor="middle">change of k1 from the calibrated value</text>
<line class="ref dotted" x1="273.0" x2="273.0" y1="18" y2="246"/>
<polyline class="line s1" points="56.0,35.9 92.2,43.3 128.3,50.9 164.5,59.8 200.7,66.7 236.8,72.7 273.0,76.7 309.2,75.4 345.3,71.6 381.5,66.6 417.7,60.4 453.8,55.3 490.0,49.8"/>
<circle class="dot s1" cx="56.0" cy="35.9" r="3.5"><title>synthetic lines, k1 -0.030: 0.429 px</title></circle>
<circle class="dot s1" cx="92.2" cy="43.3" r="3.5"><title>synthetic lines, k1 -0.025: 0.424 px</title></circle>
<circle class="dot s1" cx="128.3" cy="50.9" r="3.5"><title>synthetic lines, k1 -0.020: 0.420 px</title></circle>
<circle class="dot s1" cx="164.5" cy="59.8" r="3.5"><title>synthetic lines, k1 -0.015: 0.414 px</title></circle>
<circle class="dot s1" cx="200.7" cy="66.7" r="3.5"><title>synthetic lines, k1 -0.010: 0.410 px</title></circle>
<circle class="dot s1" cx="236.8" cy="72.7" r="3.5"><title>synthetic lines, k1 -0.005: 0.406 px</title></circle>
<circle class="dot s1" cx="273.0" cy="76.7" r="3.5"><title>synthetic lines, k1 +0.000: 0.404 px</title></circle>
<circle class="dot s1" cx="309.2" cy="75.4" r="3.5"><title>synthetic lines, k1 +0.005: 0.405 px</title></circle>
<circle class="dot s1" cx="345.3" cy="71.6" r="3.5"><title>synthetic lines, k1 +0.010: 0.407 px</title></circle>
<circle class="dot s1" cx="381.5" cy="66.6" r="3.5"><title>synthetic lines, k1 +0.015: 0.410 px</title></circle>
<circle class="dot s1" cx="417.7" cy="60.4" r="3.5"><title>synthetic lines, k1 +0.020: 0.414 px</title></circle>
<circle class="dot s1" cx="453.8" cy="55.3" r="3.5"><title>synthetic lines, k1 +0.025: 0.417 px</title></circle>
<circle class="dot s1" cx="490.0" cy="49.8" r="3.5"><title>synthetic lines, k1 +0.030: 0.420 px</title></circle>
<polyline class="line s2" points="56.0,178.1 92.2,180.5 128.3,182.3 164.5,184.0 200.7,190.3 236.8,193.7 273.0,195.0 309.2,199.8 345.3,200.6 381.5,200.8 417.7,202.3 453.8,201.9 490.0,204.5"/>
<circle class="dot s2" cx="56.0" cy="178.1" r="3.5"><title>real edges, k1 -0.030: 0.342 px</title></circle>
<circle class="dot s2" cx="92.2" cy="180.5" r="3.5"><title>real edges, k1 -0.025: 0.340 px</title></circle>
<circle class="dot s2" cx="128.3" cy="182.3" r="3.5"><title>real edges, k1 -0.020: 0.339 px</title></circle>
<circle class="dot s2" cx="164.5" cy="184.0" r="3.5"><title>real edges, k1 -0.015: 0.338 px</title></circle>
<circle class="dot s2" cx="200.7" cy="190.3" r="3.5"><title>real edges, k1 -0.010: 0.334 px</title></circle>
<circle class="dot s2" cx="236.8" cy="193.7" r="3.5"><title>real edges, k1 -0.005: 0.332 px</title></circle>
<circle class="dot s2" cx="273.0" cy="195.0" r="3.5"><title>real edges, k1 +0.000: 0.331 px</title></circle>
<circle class="dot s2" cx="309.2" cy="199.8" r="3.5"><title>real edges, k1 +0.005: 0.328 px</title></circle>
<circle class="dot s2" cx="345.3" cy="200.6" r="3.5"><title>real edges, k1 +0.010: 0.328 px</title></circle>
<circle class="dot s2" cx="381.5" cy="200.8" r="3.5"><title>real edges, k1 +0.015: 0.328 px</title></circle>
<circle class="dot s2" cx="417.7" cy="202.3" r="3.5"><title>real edges, k1 +0.020: 0.327 px</title></circle>
<circle class="dot s2" cx="453.8" cy="201.9" r="3.5"><title>real edges, k1 +0.025: 0.327 px</title></circle>
<circle class="dot s2" cx="490.0" cy="204.5" r="3.5"><title>real edges, k1 +0.030: 0.325 px</title></circle>
<line class="line s1" x1="498" x2="512" y1="49.8" y2="49.8"/><text class="lab" x="518" y="53.8">synthetic lines</text>
<line class="line s2" x1="498" x2="512" y1="204.5" y2="204.5"/><text class="lab" x="518" y="208.5">real edges</text>
</svg>
<!-- /generated:fig7-2-chart -->
<figcaption><b>Figure 7.2.</b> The 25th percentile of chain straightness on cam0 as <i>k</i><sub>1</sub> is moved around its calibrated value: 300 synthetic straight lines through the same model, and 213 edge chains from 30 real images. Code: <code>labs/ch07/lines.py</code>, <code>chart.py</code>.</figcaption>
</figure>

<!-- generated:fig7-2-table -->
| change of k1 | synthetic lines (px) | real edges (px) |
|---:|---:|---:|
| −0.030 | 0.429 | 0.342 |
| −0.025 | 0.424 | 0.340 |
| −0.020 | 0.420 | 0.339 |
| −0.015 | 0.414 | 0.338 |
| −0.010 | 0.410 | 0.334 |
| −0.005 | 0.406 | 0.332 |
| +0.000 | 0.404 | 0.331 |
| +0.005 | 0.405 | 0.328 |
| +0.010 | 0.407 | 0.328 |
| +0.015 | 0.410 | 0.328 |
| +0.020 | 0.414 | 0.327 |
| +0.025 | 0.417 | 0.327 |
| +0.030 | 0.420 | 0.325 |
<!-- /generated:fig7-2-table -->

The real chains do worse than flat: they keep improving towards +0.03 on all three cameras. A college is full of edges that are not straight, such as arches, tracery, worn steps and the curved bay of Figure 7.1, and some of them are among the straightest quarter of short chains. The plumb line with short natural edges is not a calibration check at this level. Long, known-straight edges, such as a ruler or a building corner filling the frame, would be. The ledger of the course records the check as built before its sensitivity was computed.

## 7.5 Photometric effects

**Vignetting**, the fall of brightness towards the edge of the field, is measured with a uniformly lit target: a flat field. The lab averaged 30 images per camera and found brightness profiles that rise and fall with the scene, with sky at the top and grass at the bottom, rather than with the lens. Thirty natural images cannot separate the two, so no vignetting curve is reported.

**White balance.** The mean colour of the images, as ratios to green, differs between cameras and over the sequence: cam0 has a median R/G of 1.04 and B/G of 1.09, and cam2 1.06 and 1.06. On each camera the ratios move by 0.07 to 0.16 between the 5th and 95th percentile of the 30 images. Some of that is the scene, brick against sky. Some may be automatic white balance, which this recording does not log. Anything that compares colours across cameras or along the sequence has to correct for it, and Chapter 37 has to when it colours the map.

**Lighting between sessions.** Keble College 02 to 05 were recorded on the same afternoon, 12 March 2024. Over an afternoon the sun moves, shadows move and exposure follows. Methods that compare images across sequences, from loop closure to radiance fields, inherit those differences.

## Lab: undistort, compare, look for straight lines

`labs/ch07/lines.py` reads both calibrations, compares them (C2), extracts edge chains from 30 images per camera spread over the sequence, scans $k_1$ on real and synthetic chains, and writes Figure 7.1. The result is above: C2 fails on two cameras, with the principal point as the measured cause, and the plumb-line check is withdrawn as unanswerable.

## Run it yourself

The lab reads 90 images from `raw/images.zip` (16 GB in all) and the two calibrations. It took 42 s on the course's compute server.

```bash
python -m pytest tests/test_ch07.py
SPIRES_ROOT=<dataset root> python -W error -m labs.ch07.lines runs/ch07/lines --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch07.lines runs/ch07/lines
python labs/ch07/chart.py runs/ch07
```

The dataset's `calibration/cam{0,1,2}.yaml`, `sequences/2024-03-12-keble-college-04/raw/images.zip` and `processed/colmap/transforms_colmap.json` must be under the dataset root. The lab ends with `"PASS": false`, the C2 failure. Published outputs are in `results/ch07/`. Values to compare:

| File and key | Value |
|---|---|
| `lines/full/lines.json`, `cameras.cam2.C2.p95_px` | 6.1475 |
| `lines/full/lines.json`, `cameras.cam2.C2.p95_px_with_kalibr_principal_point` | 0.76845 |
| `lines/full/lines.json`, `cameras.cam0.k1scan.synthetic_argmin` | 0.0 |

## Exercises

1. **Pinhole or fisheye.** For $f$ = 698 px, where does a ray at 30°, 60° and 80° land under the pinhole and the equidistant model?
   *Answer: pinhole 403, 1,209 and 3,959 px; equidistant 365, 731 and 975 px (before the small $k$ terms)*
2. **Field of view.** The image is 1440 px wide with $c_x \approx 713$ px. Using $r = f\theta$ only, estimate the horizontal field of view. The measured value is 124°; why is it larger?
   *Answer: $\theta = 713/698 = 1.02$ rad, so about 117°. $k_1 < 0$ makes $\theta_d < \theta$, so a given pixel radius corresponds to a larger angle*
3. **Newton's step.** Write the derivative of $\theta_d(\theta)$ used by `unproject`.
   *Answer: $1 + 3k_1\theta^2 + 5k_2\theta^4 + 7k_3\theta^6 + 9k_4\theta^8$*
4. **What 5.7 px means.** cam2's principal points differ by 5.7 px. What angle is that, and how far does it move a point 25 m away?
   *Answer: $5.7/698 = 8.2$ mrad, 0.47°; 20 cm at 25 m*
5. **A sensitive enough plumb line.** On a straight edge spanning angles from 0 to 60° off axis, how far does the edge's middle move when $k_1$ changes by 0.005? Is a 0.3 px noise floor enough to see it?
   *Answer: at $\theta = 1.05$ rad, $\Delta r = f \times 0.005\,\theta^3 = 4.0$ px at the far end and $0.5$ px at the middle (0.52 rad). A single long chain would show it, while the median of short chains near the centre does not*
6. **Blur budget.** How long may the exposure be for blur under 1 px when the camera turns at 2 rad/s?
   *Answer: $1/(698 \times 2) = 0.72$ ms*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Kannala, J. and Brandt, S. S. (2006). A generic camera model and calibration method for conventional, wide-angle, and fish-eye lenses. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 28(8), 1335–1340. [I]
- Brown, D. C. (1971). Close-range camera calibration. *Photogrammetric Engineering* 37(8), 855–866. Radial and decentring distortion, and the plumb-line method. [P]
- Devernay, F. and Faugeras, O. (2001). Straight lines have to be straight. *Machine Vision and Applications* 13(1), 14–24. [I]
- Zhang, Z. (2000). A flexible new technique for camera calibration. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 22(11), 1330–1334. [P]
- Furgale, P., Rehder, J. and Siegwart, R. (2013). Unified temporal and spatial calibration for multi-sensor systems. *IEEE/RSJ International Conference on Intelligent Robots and Systems*, 1280–1286. Kalibr. [P]
- Schönberger, J. L. and Frahm, J.-M. (2016). Structure-from-motion revisited. *IEEE Conference on Computer Vision and Pattern Recognition*, 4104–4113. COLMAP. [P]

## State of this chapter

| Item | Status |
|---|---|
| 7.1–7.2 pinhole and fisheye models | written; `recon3d/camera.py` with 4 tests against hand-worked values |
| 7.3 shutters and blur | described; shutter type and exposure times not measured |
| 7.4 calibration quality | **C2 fails** on cam1 and cam2, cause tested (principal point); **C1 withdrawn** as unanswerable before the full run |
| 7.5 photometric effects | white balance measured; vignetting not measurable from scene images |
| Exercises | answers checked by hand or read from the run |
| Re-run from a clean clone of commit `b598803` | both result files and the figure byte-identical; 46 tests pass |
