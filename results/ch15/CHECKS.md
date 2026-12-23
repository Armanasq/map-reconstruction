# Chapter 15: run records

`labs/ch15/accumulate.py` (records in `accumulate/`), `labs/ch15/far.py` (`far/`) and `labs/ch15/far_returns.py` (`far_returns/`). Criteria were written before the first scored run.

| Check | Demanded | Result | |
|---|---|---|---|
| S1 | plane with 1 % of points 0.3 to 1 m off it: the outlier filter removes at least 95 % of those and at most 1 % of the plane | 100 %, 0 % | pass |
| D1 | identical second copies over all sweeps equal Chapter 11's 189,860,073 to within 0.001 % | equal | pass |
| A1 | returns read, written to squares and counted in voxels are equal | 202,706,152 each | pass |
| K2, `far.py` | six random points judged to lie behind the survey, viewed in the camera images: at least four show an opening | 2 of the 5 that projected into an image, then 2 of 5 (and one dark recess) | **failed twice** |
| K2, `far_returns.py` | the same, with each return's own beam | 4 of 6 (one outside every image); 5 of 6 on the 5-sweep run | pass |
| E1 | the last echo of a split firing is at least twice as common among returns behind the survey as overall | 84.7 % against 4.2 % | pass |
| E0 | returns kept = single echoes + one per identical pair + two per split pair | 2,090,560 | pass |

- `far.py` took the nearest position on the path as the viewpoint, because the voxel map stores none. `labs/ch15/diag_k2.py` found that 95 % of the points have a clear line of sight from some other position within 60 m. Taking the crops from there did not make the check pass, and the full sample was not run. Mirror images in glass were tested as a cause and not supported (points reflected across the façade: median 1.03 m from the survey, control 0.69 m)
- `far_returns.py` replaced it with the unchanged criterion. Runs on 5 and on 69 sweeps
- The planned fly-through of the map was not made. It needs a decimated copy coloured by error
- A second run from a clean copy (commits `258121d` and `907af8f`) reproduced all outputs exactly
