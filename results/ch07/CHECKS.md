# Chapter 7: run records

| Check | Demand | Outcome |
|---|---|---|
| C1 | the straightest quarter of the edge chains is straightest within 0.005 of Kalibr's k1 | withdrawn before the full run: on 300 synthetic lines the score changes by 0.025 px over ±0.03, about 0.001 px for a step of 0.005 |
| C2 | Kalibr and COLMAP agree within 3 px at the 95th percentile over a grid of the image | fails: cam0 1.47, cam1 3.85, cam2 6.15 px. With Kalibr's principal point in COLMAP's model 0.55, 1.69, 0.77 px |

- `labs/ch07/lines.py`, smoke run with 2 images per camera, full run with 30. Records: `lines/{smoke,full}/lines.json`
- Second run from a clean clone of commit `78eca4f`: both result files and the figure byte-identical, 46 tests passed
- The comparison in the lab does not take off COLMAP's half pixel. With it off: 1.71, 4.19, 5.61 px; after the best turn of the camera 0.74, 2.14, 1.64 px (Section 7.4, computed on the page)
- Statement corrected on 23 Dec: vignetting was called not measurable from images of the walk. It is, from the same surface seen in two frames (Section 7.5)
- `labs/ch07/diag_scan.py` (23 Dec), rule written before the full run: the same scan of k1 on exactly straight edges that carry the real chains' own errors in shuffled order. Score of the straightest quarter from −0.03 to +0.03: cam0 0.349 to 0.333 px (real chains 0.352 to 0.336), cam1 0.346 to 0.329 (0.348 to 0.327), cam2 0.336 to 0.317 (0.336 to 0.317). Lowest at the end of the scan on all three, so curved edges are not needed to explain the fall. Records: `diag_scan/{smoke,full}/diag_scan.json`
- Statements corrected on 23 Dec: the fall of the scan was blamed on curved edges of the building; blur was said to come mostly from turning on all cameras (true of cam0 only); a point 120° from the axis is drawn 547 px from the principal point, not 522
- Prediction that failed (Section 7.4, simulated target kept in the middle of the image): a few pixels of error in the corners were expected, the error exceeds 1,000 px
