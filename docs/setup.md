# Setup

Every chapter runs its methods on the Oxford Spires data and checks the result before showing it. This page sets up what all chapters share. Each chapter then lists the files it downloads and the commands that rebuild its numbers and figures, under "Run it yourself".

## What you need

- Linux on x86-64. The course is developed and tested there. Other systems may work with `configs/environment.yml` but are not tested
- [conda](https://conda-forge.org/download/) or [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html)
- [Blender](https://www.blender.org/download/lts/) 4.5 LTS, for the figures only
- 16 GB of memory. The largest step of Chapter 1 uses about 12 GB
- Disk for the data: 6.2 GB for Chapter 1, more as later chapters add sequences

A graphics card is not required for the computations. Blender renders the figures on an NVIDIA card through OptiX or CUDA when it finds one, and falls back to the processor otherwise. That path is slower and has not been timed for this course.

## Get the code

```bash
git clone https://github.com/Armanasq/map-reconstruction.git
cd map-reconstruction
```

## Create the environment

Two files describe the same environment. Use the lock file to get exactly the packages that produced the published results:

```bash
micromamba create -n recon3d -f configs/conda-linux-64.lock
micromamba activate recon3d
```

With conda, the first line is `conda create -n recon3d --file configs/conda-linux-64.lock`.

`configs/environment.yml` lists only the direct dependencies and leaves the solver to choose every version on the day you run it:

```bash
conda env create -f configs/environment.yml
conda activate recon3d
```

The two can differ. Before `numpy>=2` was added to `environment.yml`, the solver chose numpy 1.26 and scikit-image 0.20, although the lock file holds numpy 2.4 and scikit-image 0.26. A full Chapter 1 run with those older versions still reproduced every published number to the digits printed. With the bound, the file solved on 15 December 2026 to the same 311 packages at the same versions as the lock. That agreement lasts only until conda-forge publishes new versions. The published results were made with the locked versions. [Chapter 2](02-tools-and-environment.md#21-a-reproducible-environment-and-its-lock-file) shows how to compare the two yourself.

## Install Blender

Download Blender 4.5 LTS from [blender.org](https://www.blender.org/download/lts/) and unpack it. The scripts call `blender` from the path. If it is elsewhere, point to it:

```bash
export BLENDER=/path/to/blender-4.5-linux-x64/blender
```

## Download the data

The scripts read the dataset in its own layout from `data/spires`, or from the folder named by `SPIRES_ROOT`. Each chapter downloads only the files it uses. For Chapter 1:

```bash
hf download ori-drs/oxford_spires_dataset --repo-type dataset --local-dir data/spires \
    sequences/2024-03-12-keble-college-04/raw/lidar-clouds.zip \
    sequences/2024-03-12-keble-college-04/processed/trajectory/gt-tum.txt \
    ground_truth_map/keble-college/merged-cloud-1cm.pcd
```

The dataset is licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) by its authors, for non-commercial use. If you publish results made with it, cite Tao et al. (2025). The full reference is in [`CITATION.cff`](https://github.com/Armanasq/map-reconstruction/blob/main/CITATION.cff).

## Check the installation

```bash
python -m pytest tests
```

The tests need no data and take about a second. They compare the code with answers worked out by hand, such as the byte count of a point-cloud file and the cells one ray crosses in an occupancy grid. All of them must pass before a chapter is run.

## How the repository is organised

| Folder | Contents |
|---|---|
| `docs/` | the text of the course, which is this site, and its figures in `docs/assets/` |
| `recon3d/` | code shared by all chapters: reading the data, trajectories, de-skewing |
| `labs/chNN/` | the runnable work of chapter NN: data runs, acceptance tests, figures |
| `tests/` | known-answer tests of the code, no data needed |
| `results/chNN/` | the small outputs of the published run of chapter NN, to compare yours against |
| `configs/` | the environment, as a lock file and as a list of dependencies |
| `data/` | where the downloaded dataset goes. It is never committed |

Runs write to `runs/`, which is not committed either. A typical chapter runs its scripts with `--smoke` first. A smoke run uses the same code and data on a small part of it, and prints `"PASS": true` only if the chapter's acceptance tests hold. Only then does the full run start.

## Build this site locally

```bash
pip install -r requirements-docs.txt
mkdocs serve
```
