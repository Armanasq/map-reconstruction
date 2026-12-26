# 3D Map Reconstruction from Real Sensor Data

[![tests](https://github.com/Armanasq/map-reconstruction/actions/workflows/tests.yml/badge.svg)](https://github.com/Armanasq/map-reconstruction/actions/workflows/tests.yml)
[![site](https://github.com/Armanasq/map-reconstruction/actions/workflows/pages.yml/badge.svg)](https://armanasq.github.io/map-reconstruction/)
[![code: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-blue)](LICENSE-docs.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/front/map-dark.webp">
  <img src="docs/assets/front/map.webp" alt="Aerial view of two college quadrangles drawn from LiDAR points: walls with window openings and gables around two lawns, a chapel between them, trees at the left. The roofs are missing, because the sensor was carried at head height.">
</picture>

*Keble College, Oxford, from 6,825 LiDAR sweeps recorded on one walk of eleven minutes. Built in [Chapter 1](https://armanasq.github.io/map-reconstruction/01-what-3d-map-reconstruction-is/).*

This is a course on turning recordings like that walk into a 3D map, and on finding out how wrong the map is. You write
the methods yourself in Python, from the first range measurement to signed distance fusion, LiDAR-inertial odometry,
structure from motion and Gaussian splatting. They run on raw data of the
[Oxford Spires dataset](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/), and every map is scored against a
terrestrial laser survey of the same buildings.

**Read it at <https://armanasq.github.io/map-reconstruction/>.**

You need linear algebra, probability and Python. No experience with 3D reconstruction is assumed.

[What it covers](#what-it-covers) · [Results](#results) · [Start](#start) · [The library](#the-library) · [Reproducing a chapter](#reproducing-a-chapter) · [Limits](#limits) · [Citing](#citing) · [Licences](#licences)

## What it covers

```mermaid
flowchart LR
  L["LiDAR sweeps"] --> D["read and de-skew<br/>Ch. 6, 11, 14"]
  I["inertial data"] --> O
  D --> O["trajectory<br/>Ch. 26–31"]
  C["camera images"] --> V["structure from motion,<br/>stereo, NeRF, splats<br/>Ch. 32–36"]
  O --> F["fusion into a map<br/>Ch. 15–20"]
  D --> F
  F --> S["score against<br/>the survey<br/>Ch. 12–13"]
  V --> S
  F --> M["colour, change,<br/>several walks<br/>Ch. 37–40"]
  V --> M
```

| Part | Chapters |
|---|---|
| A. Foundations | [1 What 3D map reconstruction is](https://armanasq.github.io/map-reconstruction/01-what-3d-map-reconstruction-is/) · [2 Tools](https://armanasq.github.io/map-reconstruction/02-tools-and-environment/) · [3 Mathematical toolkit](https://armanasq.github.io/map-reconstruction/03-mathematical-toolkit/) · [4 Rotations and frames](https://armanasq.github.io/map-reconstruction/04-rotations-and-frames/) · [5 Geometry of 3D data](https://armanasq.github.io/map-reconstruction/05-geometry-of-3d-data/) |
| B. Sensors and the dataset | [6 LiDAR](https://armanasq.github.io/map-reconstruction/06-lidar-as-a-measuring-instrument/) · [7 Cameras](https://armanasq.github.io/map-reconstruction/07-cameras/) · [8 Inertial sensing](https://armanasq.github.io/map-reconstruction/08-inertial-sensing/) · [9 Calibration and time](https://armanasq.github.io/map-reconstruction/09-calibration-and-time-synchronisation/) · [10 Oxford Spires](https://armanasq.github.io/map-reconstruction/10-the-oxford-spires-dataset/) · [11 Reading the data correctly](https://armanasq.github.io/map-reconstruction/11-reading-the-data-correctly/) |
| C. Measuring a reconstruction | [12 Evaluation](https://armanasq.github.io/map-reconstruction/12-evaluating-a-3d-reconstruction/) · [13 Experiments and statistics](https://armanasq.github.io/map-reconstruction/13-experiments-statistics-and-reproducibility/) |
| D. A first map from reference poses | [14 De-skewing](https://armanasq.github.io/map-reconstruction/14-motion-distortion-and-de-skewing/) · [15 Point-cloud maps](https://armanasq.github.io/map-reconstruction/15-accumulating-a-point-cloud-map/) |
| E. Surfaces and volumetric fusion | [16 Surfaces from points](https://armanasq.github.io/map-reconstruction/16-surfaces-from-points/) · [17 Occupancy and free space](https://armanasq.github.io/map-reconstruction/17-occupancy-and-free-space/) · [18 Signed distance fusion](https://armanasq.github.io/map-reconstruction/18-truncated-signed-distance-fusion/) · [19 VDBFusion](https://armanasq.github.io/map-reconstruction/19-vdbfusion-on-spires/) · [20 Error and observations](https://armanasq.github.io/map-reconstruction/20-error-against-the-number-of-observations/) |
| F. Forward-model fusion (optional) | [21 EM and variational EM](https://armanasq.github.io/map-reconstruction/21-from-em-to-variational-em/) · [22 The firing model](https://armanasq.github.io/map-reconstruction/22-the-physical-firing-model/) · [23 Batch reference](https://armanasq.github.io/map-reconstruction/23-a-batch-reference-implementation/) · [24 Range error](https://armanasq.github.io/map-reconstruction/24-range-error-and-identifiability/) · [25 Beams that pass](https://armanasq.github.io/map-reconstruction/25-batch-reconstruction-of-the-keble-college-04-sequence/) |
| G. Estimating the trajectory | [26 State estimation](https://armanasq.github.io/map-reconstruction/26-state-estimation/) · [27 Registration](https://armanasq.github.io/map-reconstruction/27-point-cloud-registration/) · [28 LiDAR odometry](https://armanasq.github.io/map-reconstruction/28-lidar-odometry/) · [29 LiDAR-inertial odometry](https://armanasq.github.io/map-reconstruction/29-lidar-inertial-odometry/) · [30 Loop closure](https://armanasq.github.io/map-reconstruction/30-loop-closure-and-pose-graph-optimisation/) · [31 Trajectory refinement](https://armanasq.github.io/map-reconstruction/31-refining-the-trajectory-against-the-map/) |
| H. Reconstruction from images | [32 Multi-view geometry](https://armanasq.github.io/map-reconstruction/32-multi-view-geometry/) · [33 Structure from motion](https://armanasq.github.io/map-reconstruction/33-structure-from-motion/) · [34 Multi-view stereo](https://armanasq.github.io/map-reconstruction/34-multi-view-stereo/) · [35 Radiance fields](https://armanasq.github.io/map-reconstruction/35-neural-radiance-fields/) · [36 Gaussian splatting](https://armanasq.github.io/map-reconstruction/36-gaussian-splatting/) |
| I. Multi-sensor, site-scale mapping | [37 LiDAR and cameras](https://armanasq.github.io/map-reconstruction/37-fusing-lidar-and-cameras/) · [38 Dynamic scenes and change](https://armanasq.github.io/map-reconstruction/38-dynamic-scenes-and-change/) · [39 A whole site](https://armanasq.github.io/map-reconstruction/39-mapping-a-whole-site/) · [40 Capstone](https://armanasq.github.io/map-reconstruction/40-capstone-a-full-map-from-raw-data/) |
| J. Research practice | [41 Comparing published results](https://armanasq.github.io/map-reconstruction/41-reading-reproducing-and-comparing-published-results/) · [42 Open problems](https://armanasq.github.io/map-reconstruction/42-open-problems-and-how-to-extend-this-work/) |

Parts A to E are the core: one complete LiDAR reconstruction under the dataset's reference trajectory. Part G replaces
that trajectory with your own.

In each chapter, numbered sections derive the method, a hands-on page builds it function by function on real data, and a
lab runs it on the whole recording. Exercises have worked solutions, and some run in the browser.

## Results

The numbers are from one walk, Keble College 04, unless a row names another. Precision is the share of the map within
5 cm of the survey, recall the share of the survey within 5 cm of the map.

| Reference poses, 11 minutes | Precision | Recall |
|---|---:|---:|
| Point map, 1 cm voxels | 0.807 | 0.910 |
| Poisson surface, trimmed | 0.537 | 0.868 |
| Signed distance fusion, written in the course | 0.593 | 0.840 |
| VDBFusion, first return of each beam | 0.853 | 0.758 |

VDBFusion runs with its published minimum weight, which removes thinly observed voxels, and the course's fusion
has no such filter. Without it, and with duplicate returns removed, VDBFusion reaches 0.613 and 0.840.

| Trajectory estimated in the course's labs, 782 m | RMS error (m) | Median error (m) |
|---|---:|---:|
| LiDAR odometry | 29.8 | 25.9 |
| LiDAR-inertial odometry | 0.353 | 0.112 |
| The same, with loops closed | 0.125 | 0.112 |

The error is the distance to the reference trajectory after one rigid alignment. Closing the loops corrects the height,
where the odometry had drifted, and leaves the typical pose as it was.

The labs are separate programs. [Chapter 40](https://armanasq.github.io/map-reconstruction/40-capstone-a-full-map-from-raw-data/)
joins the code that readers write into one system, which goes from raw LiDAR and inertial data to a map. It was run with
the same settings at two sites:

| System of Chapter 40, loops closed | RMS error (m) | Precision, 10 cm | Recall, 10 cm |
|---|---:|---:|---:|
| Keble College 04, 782 m | 0.057 | 0.762 | 0.817 |
| Observatory Quarter 01, 397 m | 0.071 | 0.748 | 0.703 |

These maps keep one point per 10 cm voxel and are scored at 10 cm, so the two columns do not compare with the first
table. At 5 cm the precision is 0.484 and 0.487. One check of the system failed at both sites. Its map from the reference
poses had to agree with that of the labs within 0.05, and its precision is 0.14 and 0.06 higher. At Keble the cause is the
better de-skewing.

The site has
[every method, its scoring rules and the checks that failed](https://armanasq.github.io/map-reconstruction/toc/results.html).

## Look things up

| | |
|---|---|
| [Setup and troubleshooting](https://armanasq.github.io/map-reconstruction/setup/) | the environment, and what error messages mean |
| [Data files](https://armanasq.github.io/map-reconstruction/toc/data.html) | what each chapter reads, with size and SHA-256. `python -m recon3d.datafiles` checks your copies |
| [Run every chapter](https://armanasq.github.io/map-reconstruction/toc/run.html) | `python -m labs.run 18` runs the lab of Chapter 18 on a small piece of the data and compares the result with ours |
| [Notation and glossary](https://armanasq.github.io/map-reconstruction/toc/notation.html) | symbols, frames, terms and abbreviations |

## Start

To read the course and run the exercises that work in the browser, open the [site](https://armanasq.github.io/map-reconstruction/).
To run the rest, use Linux on x86-64 with [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) or conda:

```bash
git clone https://github.com/Armanasq/map-reconstruction.git
cd map-reconstruction
micromamba create -n recon3d -f configs/conda-linux-64.lock
micromamba activate recon3d
pip install --no-deps -r configs/requirements-pip.txt
python -m pytest tests          # no data needed
```

Chapter 1 needs three files of the dataset, 6.2 GB, and 16 GB of memory:

```bash
hf download ori-drs/oxford_spires_dataset --repo-type dataset --local-dir data/spires \
    sequences/2024-03-12-keble-college-04/raw/lidar-clouds.zip \
    sequences/2024-03-12-keble-college-04/processed/trajectory/gt-tum.txt \
    ground_truth_map/keble-college/merged-cloud-1cm.pcd
```

If the data is somewhere else, set `SPIRES_ROOT` to that folder. [Setup](https://armanasq.github.io/map-reconstruction/setup/)
covers conda, Blender for the figures, and building the site.

## The library

`recon3d` collects the functions as the chapters finish them, so each one is short and has a section that derives it.
This example turns and shifts a room corner by a known amount, adds 1 cm of noise and registers it back. It needs no
data:

```python
import numpy as np
from recon3d.register import difference, exp, icp, transform

rng = np.random.default_rng(0)
a, b = rng.uniform(0, 4, (2, 3000))
zero = np.zeros(1000)
corner = np.concatenate([np.stack(c, 1) for c in (
    (a[:1000], b[:1000], zero),            # floor
    (a[1000:2000], zero, b[1000:2000]),    # wall
    (zero, a[2000:], b[2000:]))])          # wall

true = exp(np.array([0.02, -0.03, 0.10, 0.15, -0.10, 0.05]))   # turn (rad), shift (m)
seen = transform(np.linalg.inv(true), corner) + rng.normal(0, 0.01, corner.shape)

fit = icp(seen, corner)
print("start: %.3f m, %.2f deg off" % difference(true, np.eye(4)))
print("after: %.4f m, %.3f deg off" % difference(true, fit.T))
```

```
start: 0.187 m, 6.09 deg off
after: 0.0011 m, 0.018 deg off
```

| Task | Modules in `recon3d/` |
|---|---|
| Find and read the dataset | `datafiles`, `pcd`, `spires` |
| Poses, frames, local geometry | `se3`, `geom`, `cloud` |
| Sensors | `lidar`, `firing`, `camera`, `imu` |
| Registration and trajectory | `register`, `coarse`, `odometry`, `estimate`, `inertial`, `graph`, `deskew` |
| Maps and surfaces | `voxels`, `accumulate`, `occupancy`, `tsdf`, `observations`, `mixture`, `passes`, `change` |
| Images | `multiview`, `stereo`, `render` |
| Scores, error bars, run records | `metrics`, `runrec` |
| All of it in one run | `pipeline` |

The code is written to be read. For production use, the chapters compare with the established tools, among them Open3D,
VDBFusion, GTSAM, COLMAP and KISS-ICP.

## Reproducing a chapter

Each chapter has its runs in `labs/chNN/` and the output of the published run in `results/chNN/`. Its lab page gives the
commands and the values to expect. Chapter 12, for example, scores a map with the course's metrics and with the
dataset's own evaluation code:

```bash
python -m labs.ch12.evaluate runs/ch12/evaluate <path to oxford_spires_dataset repository> --smoke
```

`--smoke` runs the same code on a small part of the data. Without it the whole recording is processed, which takes from
seconds to several hours, and up to 45 GB of memory in Chapter 15. A `run.json` beside the output holds the commit, the
package versions and the input files.

| Folder | Contents |
|---|---|
| `docs/` | the text, one folder per chapter, as a [Quarto](https://quarto.org) website |
| `recon3d/` | the library |
| `labs/` | runs and figures of each chapter |
| `results/` | published outputs, for comparison |
| `tests/` | tests with known answers, run on every push |
| `configs/` | the environment: exact lock file and dependency list |
| `data/` | where the dataset goes; never committed |

## Limits

- The survey is used only to score. No method reads it, except the simulations that need a true surface and say so
- Settings were chosen on one site, Keble College. The only other site tried with them, Observatory Quarter, is also a square between university buildings
- Checks are fixed before a run, and a failed one stays in the text. In Chapter 23 the model does not recover the parameters of its own synthetic scene, so Chapter 25 applies a simpler model to the real walk
- The code is tested on Linux only, and training in Chapters 35 and 36 was run on an NVIDIA card

## Contributing

Corrections are welcome, above all a number you cannot reproduce or a step you could not follow. Open an
[issue](https://github.com/Armanasq/map-reconstruction/issues) with the page, your command and its output.

## Citing

If the course or its code helps your work, please cite it:

```bibtex
@misc{asgharpoor2026map,
  author       = {Asgharpoor, Arman},
  title        = {{3D} Map Reconstruction from Real Sensor Data},
  year         = {2026},
  howpublished = {\url{https://armanasq.github.io/map-reconstruction/}},
  note         = {Online course. Code: \url{https://github.com/Armanasq/map-reconstruction}}
}
```

If you use the data or a figure made from it, cite the dataset too:

```bibtex
@article{tao2025oxford,
  author  = {Tao, Yifu and Mu{\~n}oz-Ba{\~n}{\'o}n, Miguel {\'A}ngel and Zhang, Lintong and Wang, Jiahao and Fu, Lanke Frank Tarimo and Fallon, Maurice},
  title   = {The Oxford Spires Dataset: Benchmarking large-scale {LiDAR}-visual localisation, reconstruction and radiance field methods},
  journal = {The International Journal of Robotics Research},
  volume  = {45},
  number  = {6},
  pages   = {839--857},
  year    = {2026},
  doi     = {10.1177/02783649251369905}
}
```

The [bibliography](docs/references.bib) holds every work the course cites.

## Licences

Code is under the [MIT licence](LICENSE) and the course text under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Figures and results made from the Oxford Spires dataset are under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), as the dataset's licence requires. The dataset is
not part of this repository. Details are in [LICENSE-docs.md](LICENSE-docs.md).

A companion course by the same author, [SLAM from the Ground Up](https://armanasq.github.io/slam-from-the-ground-up/),
covers localisation and mapping.
