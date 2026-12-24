# Chapter 34: run records

All values are in the JSON files of this folder.

## Lab (small run: 12 images and 50 LiDAR sweeps; full run: 1,007 images and 712 sweeps)
| Check, fixed before the first run | Small run | Full run |
|---|---|---|
| V1, synthetic textured plane: median depth error below 1 %, 90th percentile below 3 % | pass, 0.20 % and 0.44 % | pass, same |
| V2, box-filter ZNCC equals a direct computation within 1e-4 | pass, 2.8e-5 | pass, same |
| V3, true depths pass fusion (at least 99 %), depths scaled by 1.05 do not (below 1 %) | pass, 1.000 and 0.000 | pass, same |
| N3, N5, N6, the pose checks of Chapter 35 | pass | pass, 1.7 cm; 96.7 % and 3.9 cm; 0.31 deg |
| A1, points before merging equal the kept pixels | pass, 2,209,546 | pass, 202,340,749 |

- Small run: median depth error against the LiDAR 0.66 %, precision of the map of 50 sweeps 0.891 at 5 cm
- The first small run stopped on a warning in V2: a randomly drawn window was uniform, where ZNCC is 0/0. Such windows are drawn again, with the tolerance unchanged
- Three full runs were stopped at the 20 GiB memory limit after the depth maps were done, the third during scoring. After each change to fusion and scoring the small run was repeated: checks and LiDAR scores identical, image points the same, their scores identical or changed in the sixth decimal. The fourth full run finished in 68 minutes with a peak of 19.0 GiB and no warnings. By its log and the times of its files, the depth maps took about 13 minutes, the fusion about 3, and 49 minutes lay between the saved cloud and the end: the scores of the image cloud, the LiDAR map and its scores. These three were not timed one by one

| Stopped run | Where | What the fusion held |
|---|---|---|
| 1 | merging points | all points as rows of three float64 coordinates, merged by `np.unique` over rows |
| 2 | merging points | one sorted int64 key per voxel and its point, 32 bytes a point, copied at every merge |
| 3 | scoring, after the fusion | 64 shards of float32 points and keys, 20 bytes a point; 156,976,810 points at 15.0 GB resident |

## Predictions before the full run
- The LiDAR map's precision is above the image map's: held (0.866 against 0.569)
- The median depth error against the LiDAR is below 3 %: held (0.91 %)
- Precision and recall are both below OpenMVS's 0.766 and 0.606 [Tao et al. 2025, Table 4]: held for precision (0.569), **failed** for recall (0.743)

## Recall against the number of sweeps (`lidar_recall.json`, 23 Dec)
The lab compared all images with a fifth of the sweeps. All five fifths, each made into a map by the lab's rules:

| Check, fixed before the run | Result |
|---|---|
| R1, the first fifth gives the lab's 20,529,691 points and its recalls within 0.001 | pass, 0.6932 and 0.7853 (small run also) |
| R2, the five sets hold each of the 3,557 sweeps once | pass |
| R3, one to four fifths within 0.003 of an independent reader's program | pass |

- Prediction, made knowing the reader's values up to four fifths: all sweeps between 0.765 and 0.775 at 5 cm. Held, 0.768
- Any fifth alone gives 0.693 to 0.694 at 5 cm
- Precision was computed for the first fifth only

## Planes and resolution (Section 34.6)
A run with half the image size and 64 planes was added on 23 Dec. It gives 2.0 and 2.1 %, and with it an earlier statement fell, that the resolution is the larger cause on both images

## Near surfaces and the number of neighbours that see them (Section 34.1)
Image 300, returns at 2 to 5 m, a quarter of the resolution. With neighbours at 1.1, 2.5 and 4.8 m the median error is 5.2, 256.8 and 20.3 %. The windows of 44, 15 and 100 % of these points lie in at least two of the neighbours.

| Test, rule fixed before the run: the missing second image is the cause if both hold | Result |
|---|---|
| The one image behind at 2.2 m, alone, best of one: median below 30 % | 9.6 % |
| The group at 4.8 m without one of its two images behind, best of two: median above 100 % | 734.5 % |

An explanation tried first, that few pixels of the band are seen by two neighbours at 4.8 m and that these lie at its far end, was wrong: all of them are seen by two

## Other notes
- The lab limits the variance of a window to at least 1e-8 before it divides, and `recon3d.stereo.zncc` gives 0 to windows with a standard deviation below 0.002, half a grey level
- An earlier version of Section 34.6 said that the threshold on the score keeps uniform windows out of the lab's depth maps. That holds for white windows, which score exactly 0. For two uniform windows of another grey value, the rounding of 32-bit numbers divided by the limit gives scores as large as 119 (the lab's formula on the CPU, 23 Dec). In the images tried, 0 to 18 % of the windows are uniform, nearly all of them of grey value 255 or 254. How many wrong depths this made in the full run, before and after the vote, was not measured
- The lab's sweep runs in an environment of its own with PyTorch 2.11 and CUDA 12.8. The hands-on page uses NumPy in the course's environment
- An earlier version of the hands-on page reduced the images with a principal point wrong by an eighth of a small pixel. The lab was not affected: it counts from the corner throughout and adds 0.5 to every pixel index
- The fused cloud of 155 million points was not kept
- Repeated from a clean clone of commit `971cc11`, small and full run: every score the same
