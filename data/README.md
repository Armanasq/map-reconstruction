# Data

The course uses the [Oxford Spires dataset](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/) (Tao et al., 2026),
licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) by its authors. It is not part of this
repository. Download the files each chapter needs into this folder, which keeps the dataset's own layout:

```
data/spires/
  sequences/2024-03-12-keble-college-04/raw/lidar-clouds.zip
  sequences/2024-03-12-keble-college-04/processed/trajectory/gt-tum.txt
  ground_truth_map/keble-college/merged-cloud-1cm.pcd
```

The files above are those of Chapter 1, 6.2 GB in total:

```bash
hf download ori-drs/oxford_spires_dataset --repo-type dataset --local-dir data/spires \
    sequences/2024-03-12-keble-college-04/raw/lidar-clouds.zip \
    sequences/2024-03-12-keble-college-04/processed/trajectory/gt-tum.txt \
    ground_truth_map/keble-college/merged-cloud-1cm.pcd
```

To keep the data elsewhere, set `SPIRES_ROOT` to that folder. The byte sizes on the Hugging Face copy are
4,621,955,069 B for `lidar-clouds.zip` and 1,550,481,692 B for `merged-cloud-1cm.pcd`. A file of any other size is
incomplete.

The survey (`ground_truth_map/`) is used only to evaluate. No reconstruction step in the course reads it.
