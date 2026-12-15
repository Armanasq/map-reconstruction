# 10. The Oxford Spires dataset

Nine chapters have used one sequence of this dataset, Keble College 04, without saying much about the rest. This chapter describes the whole, from the dataset paper (Tao et al., 2025, arXiv version 2), and checks what the paper says against the files. The check turned out to be worth running: every trajectory error in the paper's benchmark table is reproduced from the released files, and one of them turns out to measure something other than what its column suggests.

## 10.1 Sites and scale

The rig was carried through six sites in Oxford and nearby, in 2024. The paper's Section 5.2 gives the extent of each site, and the dataset's website lists the sequences:

| Site | Sequences | Extent (Section 5.2) | Recorded |
|---|---:|---:|---|
| Keble College | 5 | ~18 000 | 12 March |
| Radcliffe Observatory Quarter | 2 | ~12 000 | 13 March |
| Blenheim Palace | 5 | ~14 000 | 14 March |
| Christ Church College | 6 | ~26 000 | March |
| Bodleian Library | 2 | ~37 000 | March and 20 May |
| New College | 4 | ~18 000 | 9 July |

That is 24 sequences. The dates come from the sequence names; the paper does not state them. The extents are printed with the unit "m", which cannot be right for a college quad 18 km across, and they read naturally as square metres. The introduction's "more than 20 000 m per site" does not fit the smaller sites in either reading.

Eleven of the 24 sequences are on the course's compute server, with their trajectories, and five with their raw LiDAR. The inventory below covers those eleven:

<!-- generated:sequence-table -->
| Sequence | duration | path | reference poses | raw files here |
|---|---:|---:|---:|---|
| Keble 02 | 5.0 min | 290 m | 20 Hz | none |
| Keble 03 | 4.8 min | 279 m | 20 Hz | LiDAR |
| Keble 04 | 11.3 min | 775 m | 20 Hz | LiDAR, images, IMU |
| Keble 05 | 9.7 min | 697 m | 20 Hz | none |
| Obs. Quarter 01 | 4.8 min | 394 m | 20 Hz | LiDAR |
| Obs. Quarter 02 | 4.6 min | 390 m | 20 Hz | none |
| Blenheim 01 | 6.7 min | 450 m | 20 Hz | none |
| Blenheim 02 | 6.1 min | 389 m | 20 Hz | LiDAR |
| Blenheim 05 | 5.6 min | 382 m | 20 Hz | none |
| Christ Church 02 | 9.3 min | 631 m | 20 Hz | LiDAR |
| Christ Church 05 | 13.3 min | 802 m | 13 Hz, 220 gaps | none |
<!-- /generated:sequence-table -->

The path is the reference trajectory sampled once a second, so that the sway of the hand does not add length. Keble College 04 is 680 s and 775 m: about 1.1 m/s on average, the walking pace that Chapter 8 measured.

## 10.2 The rig

The paper's Section 3.1 describes it:

- **LiDAR.** A Hesai QT64: 64 channels, 10 Hz, 104° vertical field of view, 60 m maximum range, ±3 cm typical accuracy. Chapter 6 measured it against its manual
- **Cameras.** Three fisheye cameras on a Sevensense Alphasense Core development kit, 1440 × 1080 pixels, global shutter, 20 Hz, 126° × 92.4° each, auto-exposure on. Chapter 7 calibrated them
- **IMU.** A "cellphone-grade" IMU inside the same kit, 400 Hz. The paper does not name the model. Chapter 8 measured its noise

The kit's cameras and IMU are hardware-synchronised, and each image is stamped at the middle of its exposure. The LiDAR runs freely, with its clock tied to the host by the Precision Time Protocol. Chapter 9 found the cameras within 2 ms of the LiDAR's clock.

The inventory checked the rates in the files. The LiDAR's are 10.01 to 10.03 Hz, from 2,867 to 6,828 sweeps per sequence (check V1 passed). The cameras failed check V2, which asked for 20 Hz within 1 % on each camera and for 99 % of cam0's timestamps to appear in the other two. On Keble College 04 the three cameras deliver 19.85, 19.79 and 19.78 Hz, and 98.9 % of cam0's stamps occur in cam2. The cause was tested and found. Every interval between consecutive images is a whole multiple of 50.0 ms, to within 0.13 ms. The cameras dropped 102, 145 and 153 frames over 11 minutes, each camera different ones, and with the dropped frames counted back all three run at 20.000 Hz. The longest gap is 0.25 s. The stamps of all three cameras lie on one 20 Hz grid, as hardware synchronisation should produce: 13,620 distinct times, 13,254 of them present in all three cameras.

## 10.3 The reference survey

Each site was scanned with a Leica RTC360 terrestrial laser scanner. The paper gives the scanner's "final 3D point accuracy" as 1.9 mm at 10 m and 5.3 mm at 40 m, and an average cloud-to-cloud error of 3 to 7 mm across the sites. The scans were "registered in the field and re-optimised later" in Leica's Cyclone REGISTER 360 Plus. The merged cloud of each site is released downsampled to 1 cm, 1.5 GB for Keble College.

Two of the registration reports are among the files here:

| Site | report date | scanner setups | links | bundle error | cloud-to-cloud | target error |
|---|---|---:|---:|---:|---:|---:|
| Blenheim Palace | 14 March 2024 | 20 | 50 | 6 mm | 6 mm | none |
| Radcliffe Observatory Quarter | 13 March 2024 | 19 | 26 | 6 mm | 7 mm | 6 mm |

Each report is dated the same day as that site's sequences. Whether the scanning was on that day too, the reports do not say: a registration report records when the registration was done. The Keble College report was not among the downloaded files, so this course has no survey date for its main site.

These are errors between the scans, not against an outside reference. A survey can be consistent to 6 mm and still be bent or tilted as a whole. Chapter 1 compared the LiDAR sweeps with this survey, and Chapter 12 returns to what it can and cannot vouch for.

## 10.4 Trajectories

Four trajectories come with each sequence, all in TUM format (time, position, quaternion $x, y, z, w$):

- `gt-tum.txt`, the reference. Each motion-corrected LiDAR sweep was registered to the survey by ICP inside an offline version of VILENS (Section 5.1.7). The paper states its accuracy as "approximately 1-2 cm" without saying what that figure measures. It is the trajectory the course has used since Chapter 1. It has 20 poses per second, except on Christ Church 05, where it has 13 and 220 gaps longer than 0.15 s
- `vilens-slam-tum.txt`, the LiDAR–inertial SLAM of the same group, without the survey, at about 1 Hz
- `hba-tum.txt`, the same refined by hierarchical bundle adjustment of the LiDAR, at about 1 Hz
- `colmap-tum.txt`, from COLMAP's structure from motion on images about 1 m apart. Christ Church 05 has none

The paper's Table 3 compares each with the reference: the RMS of the absolute trajectory error after an SE(3) alignment. Check R1 asked for every value it gives for the eleven sequences to be reproduced within 2 cm or 20 %. The column headed "Len" has no unit, and check L1 decided between metres and seconds before the run: it is metres, within 8 % of the measured path on every sequence.

<!-- generated:ate-table -->
| Sequence | VILENS-SLAM | HBA | COLMAP | COLMAP, with scale |
|---|---:|---:|---:|---:|
| Keble 02 | 0.063 (0.06) | 0.113 (0.11) | 0.047 (0.05) | 0.044, scale 0.999 |
| Keble 03 | 0.141 (0.14) | 0.121 (0.12) | 0.045 (0.05) | 0.042, scale 1.000 |
| Keble 04 | 0.155 (0.16) | 0.123 (0.12) | 0.070 (0.07) | 0.067, scale 1.000 |
| Keble 05 | 0.111 (0.11) | 0.129 (0.13) | 0.089 (0.09) | 0.066, scale 0.999 |
| Obs. Quarter 01 | 0.058 (0.06) | 0.050 (0.05) | 0.067 (0.07) | 0.055, scale 0.999 |
| Obs. Quarter 02 | 0.091 (0.09) | 0.080 (0.08) | 0.077 (0.08) | 0.054, scale 0.998 |
| Blenheim 01 | 0.471 (0.47) | 0.203 (0.21) | 0.079 (0.08) | 0.077, scale 1.000 |
| Blenheim 02 | 0.158 (0.16) | 0.073 (0.08) | 0.055 (0.05) | 0.042, scale 0.999 |
| Blenheim 05 | 0.957 (1.05) | 0.145 (0.14) | 0.259 (0.26) | 0.038, scale 1.005 |
| Christ Church 02 | 0.173 (0.17) | 0.122 (0.12) | 0.154 (0.15) | 0.135, scale 0.998 |
| Christ Church 05 | 0.174 (0.17) | 0.125 (0.12) | – | – |
<!-- /generated:ate-table -->

The table gives the course's value with Table 3's in brackets. R1 passed: all 32 values are reproduced, 31 of them within 1 cm. So the files are the ones the paper evaluated, and the evaluation is the usual one: each estimated pose paired with the reference interpolated at its time, positions aligned by Umeyama's method, the residual's RMS.

The last column adds what the paper did not: an alignment that may also scale. COLMAP recovers a reconstruction only up to scale, and its trajectories here were brought to metric scale before release, by a step the files do not describe. On nine sequences the fitted scale is within 0.002 of 1. On Blenheim Palace 05 it is 1.0049. The SE(3) error of 0.26 m falls to 0.038 m once the scale is free. So that cell of Table 3 measures a scale error, not a pose error: the poses of that COLMAP run are as good as on the other sequences.

## 10.5 The benchmarks

The paper defines three. Each is a different question about the same data:

1. **Localisation**: the trajectory error above, on all sequences except Keble 01, Blenheim 03 and 04, Christ Church 04 and 06, and Bodleian 01. Relative pose error is recommended for odometry
2. **Reconstruction**: precision, recall and F-score at 5 and 10 cm, with accuracy and completeness distances as in the DTU benchmark, against the survey. Four sequences: Blenheim Palace 05, Christ Church 02, Keble College 04 and Radcliffe Observatory Quarter 01
3. **Novel-view synthesis**: PSNR, SSIM and LPIPS on held-out images, one in ten within a sequence, and also on images from a different sequence of the same site

Part C of this course builds its own evaluation, starting with the reconstruction metrics. Their definitions, and the ways they reward the wrong things, are the subject of Chapters 12 to 14.

## 10.6 What to download

The course's first nine chapters needed one sequence and one survey. Keble College 04, by size:

<!-- generated:size-table -->
| File (Keble College 04) | size |
|---|---:|
| `raw/images.zip` | 16.3 GB |
| `raw/lidar-clouds.zip` | 4.6 GB |
| `processed/vilens-slam/undist-clouds.zip` | 594.4 MB |
| `raw/imu.csv` | 37.0 MB |
| `processed/colmap/transforms_colmap.json` | 2.8 MB |
| `processed/trajectory/gt-tum.txt` | 2.7 MB |
| `processed/trajectory/colmap-tum.txt` | 0.1 MB |
| `processed/trajectory/vilens-slam-tum.txt` | 0.1 MB |
| `processed/trajectory/hba-tum.txt` | 0.1 MB |
| `raw/ros2bag/1710256650_2024-03-12-15-17-31_0/metadata.yaml` | 0.0 MB |
<!-- /generated:size-table -->

Add the Keble College survey, 1.5 GB, and the calibration files, a few kilobytes. The images are three-quarters of the total, and only Chapters 7 and 9 read them. A course that skips the cameras needs about 6.5 GB. Every other sequence costs 2 to 4.4 GB of raw LiDAR, or under 0.7 GB with only the trajectories and the motion-corrected clouds.

## 10.7 What the dataset does not contain

Some gaps matter for later chapters:

- **The raw sensor packets.** The ROS 2 bag carries the point clouds as the driver produced them, not the LiDAR's UDP packets (Chapter 6). Whatever the driver dropped or merged is gone
- **Firings that returned nothing.** A point cloud has no record of them. Chapter 6 rebuilt the firing grid from ring and azimuth and found 24 % of its slots empty. Such a slot means either that the firing returned nothing, or that the driver filtered the point. Chapter 11 tests whether the two can be told apart
- **The survey date relative to the sequences.** The paper does not give it. Two registration reports are dated the day of their sequences, and the main site's is missing here
- **The calibration recordings.** Chapter 9 could check the published calibration but not redo it

Two observations from the inventory belong here too. The raw LiDAR of Christ Church 02 runs 30 s past the end of its reference trajectory, and that of Observatory Quarter 01 starts 0.9 s after it. Returns outside the reference's time span cannot be placed in the survey's frame.

## 10.8 How the course splits the data

A method tuned and tested on the same sequence reports how well it was tuned. The course therefore fixes a split now, before any reconstruction method has run:

- **Development**: Keble College 02 to 05. Keble 04 has been the working sequence so far and stays so
- **Held out**: Christ Church 02 and Radcliffe Observatory Quarter 01. Both are reconstruction benchmark sequences of other sites, and both have their raw LiDAR here. They will be opened once, in Part I, with methods and settings frozen beforehand

Blenheim Palace 05, the fourth benchmark sequence, has no raw LiDAR here, so it stays out of both sets. The inventory in this chapter read the held-out sequences' trajectories and file lists. Nothing was reconstructed from them and nothing was tuned on them.

## Run it yourself

The inventory reads only trajectories and zip directories, and takes under 20 s.

```bash
SPIRES_ROOT=<dataset root> python -W error -m labs.ch10.inventory runs/ch10/inventory --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch10.inventory runs/ch10/inventory
python labs/ch10/chart.py runs/ch10
```

It ends with `"PASS": false`, the V2 failure. The records of the published run are in `results/ch10/`. With fewer sequences on disk, L1 and R1 check only those present. Values to compare:

| File and key | Value |
|---|---|
| `inventory/full/inventory.json`, `R1.reproduced` | 32 |
| `inventory/full/inventory.json`, `sequences.2024-03-12-keble-college-04.path_m` | 775.29 |
| `inventory/full/inventory.json`, `sequences.2024-03-14-blenheim-palace-05.ate.colmap_sim3.rms_m` | 0.0384 |

## Exercises

1. **Average speed.** Using the sequence table, which sequence was walked fastest on average, and how fast?
   *Answer: Observatory Quarter 02, 390 m in 276 s, 1.4 m/s*
2. **A scale error as a position error.** A trajectory 390 m long, with its scale wrong by a factor $1 + \epsilon$, is aligned without scale. Roughly how large an $\epsilon$ produces 0.26 m of RMS error, if the trajectory spans about 100 m around its centre?
   *Answer: the error grows with distance from the centre, about $\epsilon \times 50$ m in RMS, so $\epsilon \approx 0.005$. Compare the scale the lab reports for Blenheim Palace 05*
3. **Dropped frames.** Of 13,620 grid times on Keble College 04, 13,254 have all three images. What fraction of moments lacks at least one camera, and what would a method that needs all three lose?
   *Answer: 366 of 13,620, 2.7 %*
4. **Why sample the path at 1 s.** Would summing the reference's 20 Hz steps give a longer or a shorter path than the 1 s samples?
   *Answer: never shorter. Each 1 s step is a straight chord of the 20 Hz path between the same two poses, and a chord is no longer than the path it cuts off. The extra length is the hand's sway and the reference's noise. The paper does not say how it measured "Len"; the 1 s path is within 2.2 % of it on ten of eleven sequences*
5. **The split.** Why choose held-out sequences from other sites rather than Keble College 01, which is also unused?
   *Answer: Keble 01 shares buildings, survey and day with the development sequences, so it tests less of what a method has learned about this one place. A different site tests transfer. Keble 01 is also not on disk here*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Tao, Y. et al. (2025). The Oxford Spires Dataset: benchmarking large-scale LiDAR-visual localisation, reconstruction and radiance field methods. *International Journal of Robotics Research*. doi:10.1177/02783649251369905. arXiv:2411.10546, version 2. Sections 3, 4, 5 and 6, Table 3. [R] for Table 3, [P] otherwise
- Sturm, J., Engelhard, N., Endres, F., Burgard, W. and Cremers, D. (2012). A benchmark for the evaluation of RGB-D SLAM systems. *IEEE/RSJ International Conference on Intelligent Robots and Systems*, 573–580. The TUM trajectory format and the absolute trajectory error. [I]
- Umeyama, S. (1991). Least-squares estimation of transformation parameters between two point patterns. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 13(4), 376–380. [I]

## State of this chapter

| Item | Status |
|---|---|
| 10.1–10.3 sites, rig, survey | written from the paper; rates and stamps checked: V1 passes, **V2 fails** (dropped frames, cause tested) |
| 10.4 trajectories | **R1 passes**: Table 3 re-run, 32 of 32 values; L1 passes (Len is metres) |
| 10.5 benchmarks | written from the paper |
| 10.6–10.8 sizes, gaps, split | written; the split fixed before any reconstruction method |
| Exercises | answers checked by hand or read from the run |
| Re-run from a clean clone of commit `5ccb7c0` | both result files byte-identical; 52 tests pass |
