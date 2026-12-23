# Chapter 2: run records

## Sphere (`sphere/full/sphere.json`)
Synthetic sphere of 1 m radius, truncation of three voxels.
- S1, fitted radius within half a voxel: passes at 2, 5, 10 and 20 cm
- S2, median radial error within a tenth of the voxel: passes at 2 and 5 cm (0.85 and 3.09 mm), **fails** at 10 and 20 cm (11.47 and 44.25 mm)
- S3, the mesh moved by half a voxel must fail S2 and pass S1: holds at every size
- Predicted median error, not a check: v^2/(8R). Right for the meshing step alone, wrong by a factor of ten for the full method
- Cause (`sphere/diag_sphere.json`): the curvature term of the projective distance. Rays that leave the sphere again within the truncation band were ruled out as a cause; they give 0.2 % of the samples behind the surface at 5 cm. The fitted radius error agrees with the mean radial error to within 0.1 mm at every size
- `fix_sphere/`: the same criteria with the angle weight of Curless and Levoy. S2 passes at 10 cm (6.7 mm) and still **fails** at 20 cm (32.3 mm). Its normals come from the 20 nearest end points and are within 0.07 degrees of the true ones (median). Why the weight is not enough at 20 cm was not tested further
- VDBFusion (run in Chapter 19), 5 cm only, hole filling off: median error 2.47 mm, mean +2.38 mm. Other voxel sizes and S3 not run

- Hands-on page, 5,000 rays per scanner: without the filter on unobserved voxels a second surface appears at a median radius of 0.837 m, where R - tau - v/2 = 0.825 m was expected. The 12 mm were not explained

## Export and video (`export/`, `export_dec60k/`, `fly/`)
- E1 (PLY size) and E2 (glb structure) pass
- E3, 99 % of the vertices within 1 cm of the original mesh. **Failed** for the mesh reduced to 60,000 triangles, at 15 cm. 95 % of the vertices that moved more than 5 cm belong to the 1,801 fragments of under 50 triangles. The full mesh is published, for which the distance is 0
- V1 (camera of a rendered frame, largest error 0.86 px against a limit of 3) and V2 (video file) pass
- A second render of the video from a byte-identical scene file passes V2, but its pixels differ from the published video: PSNR 41.8 dB on average, 40.1 dB at worst. The cause has not been tested

## Environment (`env_compare.json`, `env_compare_unbounded.json`, 15 December 2026)
- Without a lower bound on numpy, `environment.yml` solved to numpy 1.26.4 and scikit-image 0.20.0, where the lock holds 2.4.6 and 0.26.0. Of 295 shared packages 280 had the same version; nine appeared only in the solve (among them `pywavelets` and `dask-core`) and sixteen only in the lock (`imagecodecs` and the image codec libraries it links)
- With `numpy>=2` it solved to the lock's 311 packages at the same versions. The comparison covers names and versions, not build strings

## Run records
Five known-answer tests pass.

## Reproduction
From a clean clone of commit `095ff30` the sphere, export and environment numbers are identical; from `907af8f` those of `fix_sphere.py`. The exercise answers come from the runs or were checked by hand.
