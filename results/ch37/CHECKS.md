# Chapter 37: run records

Survey data are used for scoring only. All programs run with `python -W error`; none gave a warning.

## Colouring (`labs/ch37/colour.py`)

| Check | Criterion | Result |
|---|---|---|
| C1 | the course's fisheye projection equals the OPENCV_FISHEYE model of pycolmap within 1e-6 px on 20,000 rays per camera | PASS, 4.5e-13 px |
| C2 | a square 5 m in front of a wall hides the wall behind it: with the test at most 1 % of the hidden points visible and at least 99 % of the others | PASS with the square on a 2 cm grid (0 of 10,000 hidden visible, 149,985 of 150,801 open visible). On a 5 cm grid, the spacing of the map, 6,714 hidden points pass: FAIL |
| C3 | the survey read by hand with `struct` equals the course reader, and the file size is the header plus 64,603,395 x 24 bytes | PASS |
| C4 | every stored view lies inside its image and in front of its camera | PASS |

Smoke run (60 s): C1 to C4 PASS. The first smoke run is kept in `colour/smoke_1`. Full run: C1 to C4 PASS, 8,780,264 points, 2,029 images.

| With minus without the test | smoke | full |
|---|---|---|
| two views of a point, median | +4.7 +- 1.0 | +3.3 +- 0.8 |
| two views of a point, 90th percentile | +12.0 +- 2.7 | +6.0 +- 4.2 |
| survey residual, median | -0.10 +- 0.19 | -0.96 +- 0.18 |
| survey residual, 90th percentile | -1.45 +- 1.02 | -3.41 +- 0.70 |

Prediction before the run: the test lowers the 90th percentile of both measures. It held against the survey and FAILED for the agreement of the views.

## Completion (`labs/ch37/complete.py`)

| Check | Criterion | Result |
|---|---|---|
| D1 | the survey's rendered range agrees with the held-out returns within 5 cm (median of image medians) | PASS, 4.4 cm |
| D2 | a plane 5 m away, sampled on every other row: linear completion reproduces its range at the skipped rows within 1 mm, within 200 px of the image centre | PASS, 7.2e-6 m over 79,202 pixels |
| D3 | every held-out return used lies inside its image; input and held-out returns are disjoint | PASS, asserted per image |

Smoke run (36 images) and full run (405 images): D1 to D3 PASS. Linear minus nearest at the held-out returns: -0.197 +- 0.006 m. Temporal minus nearest against the survey: -0.081 +- 0.004 m. Both predictions held.

## Input or method (`labs/ch37/diag_complete.py`)

Smoke and full bookkeeping PASS: the three published methods give the numbers of `complete.json` again, image by image. Full run, paired over 405 images, median of the held-out errors:

| Difference | cm |
|---|---|
| nearest, sweeps within 1 s minus one sweep | -21.4 +- 0.7 |
| linear, sweeps within 1 s minus one sweep | -2.23 +- 0.20 |
| linear minus nearest, one sweep | -19.7 +- 0.6 |
| linear minus nearest, sweeps within 1 s | -0.53 +- 0.03 |

Both predictions held. Half of the rings are held out, so these are the errors of a sensor with 32 rings and not of the full 64.

## Ranges or planes (`labs/ch37/diag_planes.py`)

Bookkeeping PASS in smoke and full: linear completion gives the held-out numbers of `complete.json` again, image by image. Known answer PASS: three planes are reproduced to 7e-16 of the range. Paired over 405 images, planes minus linear on one sweep: median of the held-out errors -1.00 +- 0.04 cm, share above 10 cm -4.6 +- 0.2 points; median of the image medians 2.7 against 3.6 cm, lower in 403 images. Of 1,973,388 scored pixels 12 get no range in front of the camera. The rule was written after 22 images of camera 1 had been seen.

## Thickness of the map (`labs/ch37/diag_thick.py`)

Made-up ground 1.5 m below the camera, 3 to 14 m ahead. The corrected rule keeps 100 % when it is flat (known answer, at least 99 %: PASS), 99.4 % with a height error of 1 cm, 85 % with 2 cm and 64 % with 3 cm. The effect on the real map is measured by `diag_surface.py` (below).

## Why the test removes open ground (`labs/ch37/diag_occl.py`)

Hypothesis H1: grazing incidence. Supported if at least 80 % of the removed points are seen at more than 70 degrees from the normal and fewer than 2 % of those seen below 60 degrees are removed. Result: 78 % and 4.3 %, so REFUTED as the only cause. With a tolerance that adds the slope of the surface (`diag_cell.py`, variant "slope"), 1,838 of the 3,205 removed points are kept.

## Rules of visibility (`labs/ch37/diag_cell.py`)

Known answers. The criterion is that of C2: at most 1 % of the hidden points kept, at least 99 % of the others.

| Input | 4 x 4 cells | corrected rule | cells with slope term |
|---|---|---|---|
| A1: square on a 5 cm grid, 1 to 8 m | FAIL, 98 % to 14 % of the hidden points kept | PASS, at most 0.96 % | FAIL, as the cells |
| the same, 9 to 15 m | PASS, except at 12 m, where 98.48 % of the open points are kept: FAIL | PASS | as the cells |
| A2: square sampled like the map: no hidden point kept further inside than the sampling allows | FAIL up to 12 m | PASS at all ranges | FAIL up to 12 m |
| A3: empty ground plane, at least 99 % kept | FAIL, 36.5 % | PASS, 100 % | PASS, 100 % |

The prediction that the cells pass above 8.7 m FAILED at 12 m.

The first version of the corrected rule FAILED the first criterion at 1, 1.5, 2, 3, 4, 7 and 9 m (1.5 to 2.8 % of the hidden points kept) and the ground plane (96.8 % kept); see `diag_cell/known_1.json`. A test of the cause (`diag_cell/causes.json`) supported whole-pixel rounding for the ground. For the edge of the square it refuted the proposed bound at 1 m (4.65 px inside the edge against 3.5) and supported it from 1.5 m on. The second version uses a depth image of 2 x 2 pixels per image pixel and a second radius reduced by the depth of the scallop between two discs. Both changes were made after the failure was seen; the criteria are the first ones.

Bookkeeping (B0): with no test and with the cells the program gives `colour.json` again, in smoke and full: PASS, medians within 3e-6 levels, all counts equal. The first full run was stopped by its memory limit of 6 GB while it loaded the survey. The program then built its index in pieces, the smoke run was repeated with an identical record, and the full run was made again from the start.

| | smoke (60 s, 180 images) | full (2,029 images) |
|---|---|---|
| stored views of the cells that the corrected rule calls hidden | 10.9 % | 21.8 % |
| points that lose every view | 39,497 of 1,034,730 (3.8 %) | 332,798 of 8,747,255 (3.8 %) |
| points that gain a view | 1,595 | 7,458 |
| points that change by more than 10 levels | 21.7 % | 31.3 % |
| survey residual, corrected minus cells, median (gain fitted on the cells) | +0.14 +- 0.17 | +0.09 +- 0.06 |
| the same, 90th percentile | +0.45 +- 0.30 | -0.02 +- 0.24 |

Predictions: fewer than 1 % of the points lose every view, FAILED; fewer than 10 % change by more than 10 levels, FAILED; the corrected rule lowers the residual at the 90th percentile, FAILED.

Which rule is right about visibility (B3), judged by the survey. The corrected rule is called better if it keeps at most half as many hidden points and does not remove more visible ones.

| Percent | cells | corrected | cells with slope |
|---|---|---|---|
| smoke, 36 images: hidden points kept | 12.7 +- 2.2 | 13.0 +- 3.0 | 28.7 +- 3.2 |
| smoke: visible points removed | 24.2 +- 1.9 | 8.0 +- 0.7 | 5.0 +- 0.4 |
| full, 102 images: hidden points kept | 3.60 +- 0.48 | 0.98 +- 0.30 | 10.1 +- 0.9 |
| full: visible points removed | 45.1 +- 1.3 | 26.3 +- 1.0 | 13.4 +- 0.7 |

Corrected rule: NOT better in the smoke run, better in the full run. Cells with slope: not better in either, as predicted.

Survey colours with gain and offset fitted for each setting on one half of the 10 m blocks and scored on the other half (C2 of this program). The improvement by the published test stands if it exceeds 3 standard errors at the median or the 90th percentile.

| Difference | smoke, median | smoke, 90th | full, median | full, 90th |
|---|---|---|---|---|
| cells minus no test | -0.23 +- 0.17 | -1.24 +- 0.77 | -1.31 +- 0.16 | -2.88 +- 0.56 |
| corrected minus no test | -0.16 +- 0.10 | -1.02 +- 0.80 | -1.29 +- 0.16 | -3.03 +- 0.49 |
| slope minus no test | -0.02 +- 0.06 | -0.66 +- 0.40 | -0.89 +- 0.13 | -2.10 +- 0.47 |
| corrected minus cells | +0.07 +- 0.13 | +0.22 +- 0.34 | +0.02 +- 0.06 | -0.15 +- 0.29 |

It does not stand in the smoke run and stands in the full run.

Agreement of two views at equal time gaps, within 0.5 s (C3 of this program). The longer gap explains the failed prediction if cells minus no test at the median is within 3 standard errors of zero.

| Difference | smoke, median | full, median | full, 90th |
|---|---|---|---|
| cells minus no test | +1.0 +- 0.36 | -0.3 +- 0.6 (1,489,873 points) | -4.3 +- 3.4 |
| corrected minus no test | +0.3 +- 0.20 | -1.0 +- 0.45 | -7.7 +- 3.0 |
| corrected minus cells | -0.3 +- 0.19 | -0.33 +- 0.11 | -1.0 +- 0.30 |

Explained in both runs, in the smoke run only just (2.8 standard errors). Most of these points compare the same two images under both settings, where the difference is zero by construction; `diag_colour.py` (below, Q5) repeats the comparison without them. In the smoke run the median gap was 5.0 s with and without the test.

The slope variant and the last two comparisons were added on 23 December after a review. Their rules were written before they ran, but after the corrected rule's results on the smoke run and the first half of the full run were known.

Tests: `tests/test_ch37_occlusion.py`, 5 pass. `colour.py --closed` colours a map with the corrected rule; the full colouring program has not been run with it, only its known answer (2 of 10,000 hidden points visible at 5 cm spacing).

## The scale of the colour score (`labs/ch37/diag_colour.py`)

The rules stand in the program's docstring and were written before its first run. An outside check had raised the questions, with numbers from a sample of the points.

| Check | smoke (60 s) | full |
|---|---|---|
| S0: as many points coloured as in `diag_cell`, medians within 0.15 levels of its record | FAIL, off by 0.20 without a test, counts exact | PASS, off by at most 0.13, counts exact |
| S1: shuffled colours correlate by less than 0.01, the survey's own colours leave less than 0.001 levels | PASS | PASS |

Cause of the failed S0, by a test whose rule was written before it ran: the halves of the map are drawn anew. The score without halves gives the record with a difference of 0.0, and the recorded medians lie within the range of 20 other divisions. Supported in smoke and full.

Difference of the medians against the survey, in levels:

| Difference | smoke | full |
|---|---|---|
| no test minus one colour, first six views | -0.8 +- 0.4 | -0.15 +- 0.26 |
| cells minus one colour, first six views | -1.3 +- 0.5 | -1.42 +- 0.23 |
| cells minus shuffled, first six views | -3.3 +- 0.5 | -2.97 +- 0.18 |
| cells minus no test, first six views | -0.55 +- 0.19 | -1.27 +- 0.15 |
| cells minus no test, nearest six views | -0.05 +- 0.02 | -0.17 +- 0.03 |
| corrected minus cells, first six views | +0.17 +- 0.17 | -0.01 +- 0.07 |

Full run. Q1: the cells and the corrected rule beat both trivial answers with the first six views. No test does not beat one colour, and with the nearest six views neither colouring does. Q2: the gain of the test depends on the choice of the six views. Q3: dividing by the lens's loss of brightness changes the cells by -0.08 +- 0.07 (first six, does not help) and -0.30 +- 0.05 (nearest six, helps). Q4: the fifth of the points with the largest spread is 1.8 +- 0.4 levels further from the survey than the rest: useful as a warning.

Q5, the agreement of two views at equal gaps, without the points whose two images are the same under both settings:

| | smoke | full |
|---|---|---|
| points with equal gaps | 340,115 | 1,489,873 |
| of these, same two images | 271,159 | 959,732 |
| cells minus no test on the others, median | +5.0 +- 1.7 | -0.7 +- 2.2 |

By the rule (within 3 standard errors of zero) the gap explains the difference in both runs. The rule is too lenient here: the effect to be explained is 2.7 levels in the full run, and an error of 2.2 cannot exclude it. The pages call the question open.

`views` was rewritten after the first smoke run to reuse the views of `diag_cell`, because it would have taken three hours. The first full `score` was stopped by its memory limit of 4 GB in Q5. Q5 then went through the points in pieces. The next two full runs of `score` were stopped after 900 s, because the bootstrap multiplied integers without a fast library. `score` now multiplies floats, exact for whole numbers, and runs in three parts. After each change the smoke run was repeated and gave an identical record.

## Why the corrected rule removes visible points (`labs/ch37/diag_surface.py`)

Bookkeeping PASS on all 102 images: the counts are those of `diag_cell`, exactly. Points within 10 cm of the survey:

| Map | visible points removed | hidden points kept |
|---|---|---|
| as it is | 25.8 +- 1.1 % | 1.04 +- 0.31 % |
| without points more than 10 cm off the survey (8.6 % of the map in view) | 18.1 +- 0.8 % | 0.64 +- 0.21 % |
| the others moved onto the survey | 2.9 +- 0.3 % | 2.71 +- 0.52 % |

Hypothesis H2: the map's distance from the surface is the cause. It needed at most a quarter of the removals left (0.11 +- 0.01, met) and at most 2 % of the hidden points kept (2.7 %, NOT met). FAILED as written, although it had held in the smoke run on 6 images (1.96 %). Why the moved map lets more hidden points through was not tested.

## The survey as a depth image (`labs/ch37/diag_render.py`)

Known answers PASS: the plane fit is exact to 1.8e-15 m, and the 3 x 3 minimum on made-up ground is too near. Bookkeeping PASS: the published value of each image again, 21 images. The rendered survey is nearer than the plane through the survey points around the same ray by 2.0 +- 0.4 cm, and nearer than the LiDAR by 2.4 +- 0.4 cm. The LiDAR differs from the plane by +0.1 +- 0.3 cm. The minimum pulls the survey towards the camera: supported.

From the same program: the returns of a sweep fall on 0.63 % of the pixels at the median of 405 images (5th to 95th percentile 0.36 to 0.83 %). Planes on one sweep have a lower held-out median than nearest on the sweeps within 1 s in 232 of 405 images.

## The pictures (`labs/ch37/drawings.py`, `labs/ch37/chart_colours.py`)

`drawings.py` stops unless its cell width, range difference, disc radius and side of the square are those worked out by hand. It ran through.

`chart_colours.py`, smoke and full PASS: as many points and coloured points as in `diag_cell`, the published medians again to 0.01 levels on the same number of points, and the orientation by hand. Of 611 candidate places the one with the largest share of changed pixels is drawn (98.9 %, median 20 %). Output in `chart_colours/`. In the smoke run's place, a facade, the median difference from the survey rises with the tests: 16.8 levels without one, 17.4 with the cells, 19.0 with the corrected rule. The reason was not tested.

## Repeated from a clean clone

Commit `971cc11`, all runs of this chapter with a record of their own except `smoke_1`: every number the same. `smoke_1` in `colour/` and `diag_colour/` is from older versions of the code.
