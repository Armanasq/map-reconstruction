# 11. Reading the data correctly

A reader for binary data can be wrong and still return numbers of the right shape and plausible size. Nothing crashes. The errors surface days later as a map that is slightly worse than it should be, and by then they look like a property of the method. This chapter is about catching them at the reader. Its lab reads all 6,828 raw sweeps of Keble College 04 and checks every one, in 15 seconds.

## 11.1 What is in a PCD file

The raw sweeps are PCD files, one per revolution, inside `raw/lidar-clouds.zip`. The header of one of them, in full:

```text
# .PCD v0.7 - Point Cloud Data file format
VERSION 0.7
FIELDS x y z _ intensity _ timestamp ring _
SIZE 4 4 4 1 4 1 8 2 1
TYPE F F F U F U F U U
COUNT 1 1 1 4 1 4 1 1 14
WIDTH 56650
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS 56650
DATA binary
```

Each line matters. `SIZE` is the bytes of one element, and `COUNT` the number of elements per field. The fields named `_` are padding. With the counts, one record is

$$3 \times 4 + 4 \times 1 + 4 + 4 \times 1 + 8 + 2 + 14 \times 1 = 48 \text{ bytes.}$$

A reader that ignores `COUNT` adds up the `SIZE` line alone and gets 29 bytes. It then reads the second point starting at byte 29 of the first, and every point after that from the wrong place. The coordinates are still floats, many of them still plausible, and nothing fails. `HEIGHT 1` says the cloud is unorganised, a plain list of returns, so there is no grid position to give the mistake away either.

The course's reader, `recon3d/pcd.py`, builds a NumPy record type from all four lines, with each padded field as a byte sub-array. The timestamp is a float64 in seconds since 1970. In float32 it would be quantised to 128 s, and the reader keeps float64 throughout.

## 11.2 Byte accounting

A reader can check itself. The file's size must equal the header plus `POINTS` times the record size, and anything left over must be accounted for. For the sweep above:

$$4{,}096 + 56{,}650 \times 48 = 2{,}723{,}296 \text{ bytes},$$

which is the file's size in the zip directory. The 4,096 is the header, 240 bytes of text, and 3,856 zero bytes after the last record. Every one of the 6,828 sweeps has exactly 4,096 bytes outside its records, and all of them after the records are zero. The reader asserts this on every read: a surplus that is not zero padding, or any deficit, stops it.

That is check **B1** of the lab, and it passed on every sweep: no record with a NaN coordinate, none at zero range. An earlier version of the reader's own documentation said the padding made the whole file a multiple of 4,096 bytes. The survey showed that it is the header plus padding that is 4,096, and the documentation was corrected.

## 11.3 Timestamps

Three clocks are in play, and Chapter 10 described how the rig ties them together. In the files, each LiDAR return has its own time, each sweep has a time in its file name, and each image has a time in its name. Three checks were written for the LiDAR before the survey ran.

**T1.** The dataset paper says a sweep's timestamp "is the start time for each sweep". On all 6,828 sweeps the name's time equals the earliest return's time to within 1 µs (0.95 µs at most). Passed.

**T2** required every return to lie within 0.1002 s of its sweep's start, one revolution at 10 Hz plus the last firing. **It failed**, on 19 of the 50 smoke sweeps first, and on the full run the longest sweep spans 0.1025 s. The cause was tested in `labs/ch11/diag_t2.py`. The first idea, that a sweep holds a little more than one revolution, was wrong: no late return repeats the azimuth of an early one. Instead, every sweep starts at the same azimuth, 82.05° in the LiDAR frame, so sweeps are cut by angle and not by time. On all 50 smoke sweeps the span equals the interval to the next sweep's start plus 0.21 to 0.30 ms. That is the last firing block, 136 µs by the manual, and its second echo, 167 µs later. The interval itself varies, from 97.7 to 100.6 ms in the smoke sweeps. The spinning head's period varies by a few per cent around its mean of 99.7 ms (Chapter 10 measured 10.03 Hz).

**T3** reports the spacing of sweep starts. 710 of 6,827 intervals are off 0.1 s by more than 1 ms, between 96 and 102 ms. None is a multiple: no sweep is missing.

What this means in practice. A method that assumes each sweep lasts exactly 0.1 s, and computes each return's time from its azimuth, makes timing errors of up to 2.5 ms. At the 0.3 rad/s median turn rate of Chapter 9, that is a negligible 0.75 mrad. In a fast turn it is not. The per-point times in the file remove the question, and the course uses them.

## 11.4 Bags

The same data also comes as a ROS 2 bag, split into files of 500 s. The first of Keble College 04's holds, by its `metadata.yaml`:

| Topic | type | messages |
|---|---|---:|
| `/alphasense_driver_ros/imu` | `sensor_msgs/msg/Imu` | 199,782 |
| `/alphasense_driver_ros/cam0/debayered/image/compressed` | `sensor_msgs/msg/CompressedImage` | 9,935 |
| `/alphasense_driver_ros/cam1/…` | same | 9,909 |
| `/alphasense_driver_ros/cam2/…` | same | 9,885 |
| `/hesai/pandar` | `sensor_msgs/msg/PointCloud2` | 5,014 |

Two things follow. The LiDAR is in the bag as point clouds, as in the PCD files, so the bag cannot recover the firings that left no point. And 9,935 images in 500 s is 19.87 Hz on cam0, the same frame drops that Chapter 10 found in the image archive. The extracted files and the bag agree. Reading a bag needs its message definitions; `sensor_msgs/PointCloud2` carries its own field list with offsets, which is the same information as the PCD header and needs the same care.

## 11.5 Firings, and what a slot can be

A firing is one laser pulse of one channel at one azimuth. The QT64 fires 64 channels at each of 600 azimuths per revolution, 0.6° apart (Chapter 6), so a sweep has a grid of 38,400 firings. In dual-return mode each firing reports up to two echoes. The file has no firing index; the lab rebuilds it, by grouping returns of one ring within 0.05° of azimuth into a slot.

The outline names five states a slot can be in. Here is what the files support, over the whole sequence:

<!-- generated:states-table -->
| State | slots | share of the grid | how it is known |
|---|---:|---:|---|
| recorded | 198,357,993 | 75.65% | directly, as one or two returns |
| recorded, no echo | unknown |  | no: needs the packets or an explicit marker |
| inferred | 63,837,207 | 24.35% | from the firing grid, as a slot with no return |
| missing | 0 sweeps |  | sweep spacing; a dropped return inside a sweep looks like an inferred slot |
| invalid | 0 |  | NaN coordinates or zero range; none present |
<!-- /generated:states-table -->

Only the first and the last two are observed. Of the recorded slots, all but 3,197 have exactly two returns, and 95.72 % of those pairs are identical copies. That reproduces Chapter 6, which sampled every 20th sweep and found 24.38 % of slots empty and 95.73 % of pairs identical. Check **R1** asked for agreement within half a percentage point on every sweep, and passed.

An empty slot is the hard case. Either the pulse found nothing within range, or something answered and the return was dropped. Where the empty slots are says something about which:

<figure class="plate">
<img src="../assets/ch11/occupancy.webp#only-light" alt="A heat map with azimuth from 0 to 360 degrees across and ring 0 to 63 up. The lower half is almost entirely pale: those beams nearly always return. Above about ring 20 the map darkens upward, to 60 to 100 percent empty at the top rings, which point at the sky. At the bottom left, rings 0 to 2 between about 60 and 99 degrees azimuth form a dark block, empty in nearly every sweep, with pale cells around it." loading="lazy">
<img src="../assets/ch11/occupancy-dark.webp#only-dark" alt="A heat map with azimuth from 0 to 360 degrees across and ring 0 to 63 up. The lower half is almost entirely pale: those beams nearly always return. Above about ring 20 the map darkens upward, to 60 to 100 percent empty at the top rings, which point at the sky. At the bottom left, rings 0 to 2 between about 60 and 99 degrees azimuth form a dark block, empty in nearly every sweep, with pale cells around it." loading="lazy">
<figcaption><b>Figure 11.1.</b> Share of firing slots with no return, by ring and 3° of azimuth, over all 6,828 sweeps of Keble College 04. Code: <code>labs/ch11/survey.py</code>, <code>chart.py</code>.</figcaption>
</figure>

The upper rings point at the sky, and their empty slots are the sky: nothing to answer within 60 m. The gradient with elevation says so. The block at the bottom left says something else. On rings 0 and 1 between 60° and 99° of azimuth, and on ring 2 between 60° and 87°, the beams return nothing in 98 to 100 % of sweeps. Rings 3 and 4, a few degrees higher at the same azimuths, return in nearly every sweep, from a median 2.3 m: the ground. Beside the block, at 40° to 60°, the lowest rings include returns nearer than 0.2 m.

The survey's near-range histogram adds the rest:

<!-- generated:near-table -->
| Range | returns | share of all |
|---|---:|---:|
| 0.00–0.10 m | 0 | 0.00% |
| 0.10–0.30 m | 7,273,504 | 1.83% |
| 0.30–0.60 m | 433,761 | 0.11% |
| 0.60–1.00 m | 104,069 | 0.03% |
| 1.00–1.50 m | 903,860 | 0.23% |
<!-- /generated:near-table -->

No return is nearer than 0.104 m, and 7.3 million, 1.8 % of all, are between 0.1 and 0.3 m. They come from the six lowest rings, 35° to 52° below horizontal (`labs/ch11/diag_near.py`). 42 % of them are in cells that have a near return in at least 90 % of sweeps. That is the rig and its operator: a handle and a hand below the sensor, partly fixed and partly moving.

So the block is most likely the same structure, closer to the sensor than 0.104 m, where the sensor reports nothing. Whether nothing came back or the driver filtered the return, the files cannot say. Both leave the same empty slot. This is the answer to the question Chapter 10 left open: an empty slot cannot be classified from this data alone, but its context can make one reading far more likely than the other. A likelihood model in Part F should treat the sky's empty slots as free space up to the maximum range, and the block's as no information.

Earlier chapters dropped returns nearer than 1 m when they de-skewed (`recon3d.spires.deskew`), so none of their maps contains the operator's hand.

## 11.6 Where each quantity comes from

| Quantity | source | how it is recovered | verified by |
|---|---|---|---|
| XYZ | PCD records | `recon3d/pcd.py`, COUNT-aware | byte accounting on every sweep (B1) |
| Ring | PCD `ring` field | direct | 0 to 63 on every sweep; elevations per ring constant (Chapter 6, F1) |
| Return time | PCD `timestamp`, float64 | direct | sweep start equals the earliest return (T1); spans explained (T2) |
| Echo identity and order | not stored | pairing by ring and azimuth; the earlier time is the first echo | 166.65 µs between echoes; the earlier is nearer in all 424,017 differing pairs (Chapter 6, F4) |
| Firing column | not stored | azimuth on the 0.6° grid, each ring's phase removed | 600 per ring (Chapter 6, F2) |
| Empty firing | not stored | a grid slot with no return | can be inferred, not explained (11.5) |
| Pose | `gt-tum.txt` | SE(3) interpolation (Chapter 4) | the paper's trajectory errors reproduced from it (Chapter 10, R1) |

## 11.7 The survey

Everything in the tables above comes from one script, run on every sweep. The totals: 396,712,789 returns, 48,794 to 75,196 per sweep with a median of 57,162; 198,357,993 recorded firing slots and 63,837,207 inferred empty ones; no invalid records and no missing sweeps. The survey ends with `"PASS": false` because of T2, whose cause is known.

The survey's first map had a defect worth recording. It binned azimuths into 3° sectors directly, and rings 34 and 35 showed a dotted row. Their firings sit at a phase of 0° on the 0.6° grid, on the bin edges, so jitter moved slots between neighbouring bins. Binning by firing column, with each ring's phase removed, fixed it. A map that looks like it has structure may be showing the binning.

## 11.8 Habits

These are the habits that caught the problems above, each of which would otherwise have passed silently:

- Account for every byte. A size check costs nothing and catches the commonest reader bug
- Check a reader against a statement from outside the code: the paper's "start time for each sweep", the manual's 136 µs. Agreement between two versions of one's own code shows consistency, not correctness
- Run the check on everything, not on a sample. Here the sample and the whole agreed, which is good news, but a sample of 50 found only part of T2's range
- Write the pass criterion before the run. T2's criterion was wrong, and only because it was written first could the run show that the assumption behind it was wrong
- Look at a map of the data before trusting a statistic of it. The empty block is 1 % of slots and would vanish into any average

## Run it yourself

```bash
SPIRES_ROOT=<dataset root> python -W error -m labs.ch11.survey runs/ch11/survey --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch11.survey runs/ch11/survey
SPIRES_ROOT=<dataset root> python -W error -m labs.ch11.diag_t2 runs/ch11/diag_t2
SPIRES_ROOT=<dataset root> python -W error -m labs.ch11.diag_near runs/ch11/diag_near
python labs/ch11/chart.py runs/ch11
```

The survey uses 16 processes and took 15 s on the course's compute server. The records of the published run are in `results/ch11/`. Values to compare:

| File and key | Value |
|---|---|
| `survey/full/survey.json`, `points` | 396712789 |
| `survey/full/survey.json`, `empty_share` | 0.243472 |
| `survey/full/survey.json`, `T2.max_span_s` | 0.102468 |

## Exercises

1. **The wrong record size.** A reader takes 29 bytes per record instead of 48. How many "points" does it return for a 2,723,296-byte file with a 4,096-byte header, if it reads to the end?
   *Answer: $2{,}719{,}200 / 29 = 93{,}765$ and a fraction, against 56,650. A reader trusting `POINTS` instead returns the right count of wrong values*
2. **Float32 time.** What is the spacing of float32 values near $1.71 \times 10^9$ s, and how many sweeps does it cover?
   *Answer: $2^{30} \le 1.71\times10^9 < 2^{31}$, so the spacing is $2^{30-23} = 128$ s, 1,280 sweeps*
3. **Azimuth-derived time.** A method computes each return's time as $t_0 + 0.1\,\phi/360°$. With a revolution that actually takes 102 ms, how large is the error at the end of the sweep, and how far does a point 20 m away move during it at 1 rad/s?
   *Answer: 2 ms; 2 mrad, 4 cm*
4. **Pairs.** Of 198,354,796 two-echo slots, 95.72 % are identical. How many slots carry two different echoes, and why do most slots carry a copy?
   *Answer: about 8.5 million. In dual-return mode the sensor reports two echoes per firing; with a single surface in the beam, both are the same echo*
5. **Sky or hand.** An empty slot on ring 60 and one on ring 2 at 80° azimuth. What can a mapping method assume about each?
   *Answer: ring 60, looking at the sky, very probably saw nothing within its range: free space along the beam. Ring 2 at 80° is in the block, probably hidden by the rig within 0.1 m: no information about the scene*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Point Cloud Library. *The PCD (Point Cloud Data) file format*, version 0.7. pointclouds.org. The header fields. [I]
- Hesai Technology. *QT64 user manual*, editions Q01-en-220410 and Q01-en-241210. Firing times and dual return, as read in Chapter 6. [P]
- Tao, Y. et al. (2025). The Oxford Spires Dataset. *International Journal of Robotics Research*. doi:10.1177/02783649251369905. Section 5.1.2, the sweep timestamp. [P]
- Open Robotics. *ROS 2 bag* (rosbag2) storage and `metadata.yaml`; `sensor_msgs/msg/PointCloud2`. docs.ros.org. [P]

## State of this chapter

| Item | Status |
|---|---|
| 11.1–11.2 PCD and byte accounting | B1 passes on all 6,828 sweeps; the reader's documentation corrected |
| 11.3 timestamps | T1 passes; **T2 fails** (revolution period varies from 96 to 102 ms, cause tested); T3 reports no missing sweep |
| 11.4 bags | from `metadata.yaml`; not read message by message |
| 11.5 firings and states | R1 passes (Chapter 6 reproduced on every sweep); the empty block analysed, not explained |
| 11.6–11.8 | written |
| Exercises | answers checked by hand |
| Re-run from a clean clone of commit `26d4ce7` | all five result files byte-identical; 54 tests pass |
