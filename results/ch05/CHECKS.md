# Chapter 5: run records

All values are in the JSON files of this folder. Limits were written before the run they judge.

| Check | Demanded | Came out |
|---|---|---|
| T1 (`classify`) | recall of at least 0.85 for every class on the synthetic test scene | thin 0.651: **failed**. Planar and edge 1.000, vegetated 0.964 |
| R1 (`classify`) | at least 90 % of the points inside flat façade cells labelled planar | pass, 99.4 % of 2,825. The cells were chosen as flat from the same points, so this is agreement between two calculations and no test of the labels |
| R2 (`classify`) | median excess green at least 0.05 higher on vegetated than on planar points | pass, 0.094 against 0.018 |
| G1 (`geometry`) | point-to-triangle distances within 1e-5 m of Open3D's for 2,000 points | pass, 5.5e-7 m |
| G2 (`geometry`) | 1,838 connected components of the façade mesh, as Open3D counts | pass |
| G3 (`geometry`) | k-d tree distances equal to brute force, bit for bit, on 1,000 queries | pass |
| N1 (`knn`) | k-d tree distances equal to brute force, bit for bit, on 100 queries, points in file order and shuffled | pass |
| N2 (`knn`) | all points shuffled take at least 1.3 times as long to build as in file order | pass, 2.89 |
| N3 (`knn`) | shuffled, the build time rises with every size | pass, 0.05, 1.14, 22.0 and 32.0 s |
| Z1 (`thin_objects`) | the shares of thin points removed equal the 47.47 % and 64.22 % of `geometry` within 0.1 percentage points | pass, 47.47 % and 64.22 % |
| Z2 (`thin_objects`) | on made-up points a pole, a ball and five single points give one long group | pass |

## Cause of the failure

The test scene's 3 cm cylinder has a cross-section spread of 2.25 cm (median) and is labelled edge, because the threshold is 2 cm. The training scene could not show this. Its 1.5 cm cylinder passes with every threshold tried (2 to 5 cm) and its 4 cm cylinder fails with every one, so all thresholds scored the same and the search kept the first. With 3 cm the test recall of thin would be 1.0. The threshold was not changed, because it would then be chosen on the test scene.

## Reported without a limit

- `thin_objects` joins thin points within 12 cm. Of 2,608 groups 196 are at least 0.5 m long and five times as long as wide. They hold 32.3 % of the thin points and lose 45.5 % to statistical and 66.3 % to radius outlier removal, the rest 48.4 % and 63.2 %. Expected was that long groups lose at least as much with both filters, which is wrong for the first. Groups of fewer than ten points hold 38.6 %. `thin_objects` has not been repeated from a clean copy yet
- Statistical outlier removal takes 0.30 % of planar and 47.47 % of thin points, radius outlier removal 2.10 % and 64.22 %
- Voxel downsampling keeps the shares expected from counting cells to within 2 percentage points, for surfaces and for lines
- A nearest-neighbour query takes 3.9 µs with the tree and 0.45 s by brute force. In `knn`, on a busy machine and in processor time, it takes 8.2 µs
- `geometry` gives 7.40 s to build a tree of 10,000,000 points and 5.0 s for all 15,658,781. The smaller set had been drawn in random order. `knn` was written to test that cause (N2) and replaces the table
- The façade mesh has 3,796 triangles without area. The cause was found and tested on a synthetic wall (docstring of `labs/ch05/geometry.py`)

The runs were repeated from a clean copy of the code (commit `1822b6c`) with the same results apart from timings. `knn` has not been repeated from a clean copy yet.

## More on the mesh and the edge class

- Of the 3,796 triangles without area, 3,791 have two corners at the same place and five have three on a line. 3,794 have a corner on a voxel's centre. The synthetic wall had 20,000 rays and 1,155 voxels at exactly 0, which gave 2,731 such triangles
- Aspect ratio of the façade mesh: median 1.21, 99th percentile 30.5
- Edge class: s3 has a median of 13.8 mm and a lower quartile of 7.9 mm. Within 25° of vertical are 22 % of its normals and 39 % of the planar class's
- On the 4 cm training cylinder s1/s2 is 1.74, below the 2.5 that the thin rule asks for
