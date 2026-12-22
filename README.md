# 3D Map Reconstruction from Real Sensor Data

[![tests](https://github.com/Armanasq/map-reconstruction/actions/workflows/tests.yml/badge.svg)](https://github.com/Armanasq/map-reconstruction/actions/workflows/tests.yml)
[![site](https://github.com/Armanasq/map-reconstruction/actions/workflows/pages.yml/badge.svg)](https://armanasq.github.io/map-reconstruction/)

A hands-on course on building 3D maps from real LiDAR, camera and inertial data, using the
[Oxford Spires dataset](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/). Each method is derived, implemented,
run on the raw recordings and scored against a terrestrial laser survey of the same site.

Read it at <https://armanasq.github.io/map-reconstruction/>.

The course is written for researchers and engineers who know linear algebra, probability and Python, and nothing yet
about 3D reconstruction. The [course map](docs/toc/index.qmd) lists 42 chapters in ten parts, all published except Chapter 25,
which was stopped when the method it depends on failed its own checks (Chapter 23 says how).

## Quick start

```bash
git clone https://github.com/Armanasq/map-reconstruction.git
cd map-reconstruction
micromamba create -n recon3d -f configs/conda-linux-64.lock    # exact versions; configs/environment.yml for the latest
micromamba activate recon3d
pip install --no-deps -r configs/requirements-pip.txt          # numba, gtsam, pycolmap, kiss-icp at the tested versions
python -m pytest tests                                         # known-answer tests, no data needed
```

Then download the data a chapter needs and follow the commands on its "Run it yourself" page or at the end of its
hands-on page. [Setup](docs/setup/index.qmd) covers the
requirements, Blender for the figures and the dataset download.

## Layout

| Folder | Contents |
|---|---|
| `docs/` | the course text, a Quarto website with one folder per chapter and one page per section, and its figures |
| `recon3d/` | code shared by all chapters |
| `labs/chNN/` | the runnable work of each chapter: data runs, acceptance tests, figures |
| `tests/` | known-answer tests |
| `results/chNN/` | outputs of each chapter's published run, to compare against |
| `configs/` | the environment, as a lock file and as a dependency list |
| `data/` | where the downloaded dataset goes, never committed |

## How results are produced

Every number and figure in the course comes from a run on the dataset: of a script in `labs/`, or of the code printed on
the page itself. A script is run on a small part of the data first (`--smoke`), against acceptance tests written before the
run. A test that fails stays in the text, with its cause where a further test found one. Chapter 1 was rebuilt in a fresh copy of the repository with a newly created
environment, and every number it prints came out the same.

## Licences

Code: [MIT](LICENSE). Course text: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figures and results made
from the Oxford Spires dataset: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), as the dataset's
licence requires. The dataset is not part of this repository and its terms are set by its authors. Details:
[LICENSE-docs.md](LICENSE-docs.md).

## Citation

Cite the course with [CITATION.cff](CITATION.cff) (GitHub shows it under "Cite this repository"). If you use the data,
cite the dataset paper:

> Tao, Y., Muñoz-Bañón, M. Á., Zhang, L., Wang, J., Fu, L. F. T. and Fallon, M. (2025). The Oxford Spires Dataset:
> Benchmarking Large-Scale LiDAR-Visual Localisation, Reconstruction and Radiance Field Methods. *International Journal of
> Robotics Research*. doi:10.1177/02783649251369905
