# Chapter 21: run records

Records in `em/` and `diag_split/` (from `labs/ch21/em.py` and `labs/ch21/diag_split.py`). They come from a clean clone of commit `75e9a99`, which reproduced every number of the first runs, timings aside. The checks were written before the runs. All pass on the full run, without warnings.

| Check | Demanded | Found | Result |
|---|---|---|---|
| K1 | EM and ECME recover a synthetic mixture (13 mm, 10 mm, 0.8) and a t (nu 4) | 12.95 mm, 10.03 mm, 0.802; 4.006 | pass |
| K2 | the mean equals Chapter 18's fused value in every voxel to 1e-9 m | 6e-16 m | pass |
| K3 | log-likelihood (EM, ECME) and bound (variational) never fall | never fell | pass |
| O1 | the streamed mean equals the batch mean to 1e-12 m | 5e-16 m | pass |
| A1 | distances counted equal Chapter 18's total weight | 712,839,375 both | pass |
| R1 | triangles of the mean per square equal Chapter 18's | equal in all four | pass |
| diag_split, first cause | a start at a likelihood minimum explains 90 % of the voxels that differ between equal runs | 81.4 % | **fail** |
| diag_split, second cause | the remaining voxels have a flat likelihood | 0 % | **fail** |
| diag_split, third cause | several maxima, chosen when the shared share moves (control: other voxels) | 99.7 %, control group 25.7 % | pass |

Predictions:

- mixture and t change precision and recall by less than 0.01, from Chapter 20's Huber result (precision unchanged, recall +0.0034): failed for both models and both scores
- the variational 95 % intervals contain the truth in less than 95 % of cases: held, 92.2 %

History:

- The first short run left sigma free. It collapsed to 0.001 mm in EM, ECME and the online fit, and the variational prior N(0, 0.1^2) shrank the positions by 3.5 mm. Sigma was then fixed at 2 cm and the prior widened to N(0, 1)
- The second short run failed K2 by 7.45e-9 m, because the distances were stored in float32. They are now float64
- On the short run every robust model lowered precision, by 0.0008 to 0.0055
- The single-threaded full run was stopped after its first square, at an estimated 15 hours. The threaded version gives the same rounds and log-likelihoods on 4 million synthetic distances to 1e-15 and runs 1.4 to 5.6 times faster. It changed the mixture's share in the fifth digit on real data, which `diag_split.py` traced to voxels with several maxima
- The first threaded full run was stopped by a 20 GB memory limit and repeated at 26 GB, with a peak of 26.6 GB. The clone's run took 4 h 8 min with a peak of 26.1 GB

Corrected on the pages after the runs:

- 25 to 38 % of the distances in the uniform part were first called outliers. Measured perpendicular to the surface most of them are good readings (Section 21.7)
- two readings more than 2 sigma apart were said to make EM start in a dip. That holds for two normal densities. With a uniform part the separation is 3.8 to 4.6 sigma, depending on the share (Section 21.3)

## Added after an outside review

`slant/slant.json`, from `labs/ch21/slant.py`, on the wall of Section 21.7. Both known answers pass: 25.6 % repeats the page, and made-up normal readings give 0 % with their own cosine and 28.9 % along the beam. Uniform part of the mixture:

| Readings along the beam, multiplied by | uniform part |
|---|---:|
| 1 | 25.6 % |
| the cosine of their own beam | 3.1 % |
| the mean cosine, 0.574 | 5.2 % |
| the cosine of a random other reading | 16.2 % |
| 1, with sigma divided by the mean cosine | 9.7 % |

The length of the readings against the fixed sigma explains most of the uniform part, and the different angles of the beams little. 5.6 % of the readings are cut at 15 cm.
