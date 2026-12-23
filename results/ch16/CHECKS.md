# Chapter 16: run records

`labs/ch16/surfaces.py`, records in `surfaces/smoke` (60 sweeps) and `surfaces/full`, and `labs/ch16/diag_points.py` in `diag/`. Criteria were written before the first scored run.

| Check | Demanded | Result | |
|---|---|---|---|
| R1 (60 sweeps) | with 1 cm voxels, Chapter 15's map of the same sweeps: 1,484,030 returns in 1,426,946 voxels | equal | pass |
| A1 | returns read, written to squares and counted in voxels all 202,706,152 | equal | pass |
| M1 | sphere of radius 1 m, 20,000 points, 2 mm noise, trimmed Poisson: 99 % of samples within 5 mm, 99 % covered | above 99.99 %, 100 % | pass |
| M2 | the same sphere, ball pivoting: 99 % within 5 mm, 95 % covered | 99.9 %, 99.9 % | pass |
| M3 | room of 4 × 4 × 3 m with a cluster of 300 points in front of a wall, visibility method: 99 % of samples within 1 cm of the walls, 95 % of the walls covered, no sample within 10 cm of the cluster's centre | 100 %, 100 %, nearest 50 cm | pass, failed three times first |

- M1 and M2 first measured coverage with samples 2 cm apart against a 5 mm tolerance, which scored a complete surface at 0.18. They now sample every 1 mm. The criterion is unchanged
- M3, first failure: no tetrahedra behind the walls, so nothing could be labelled inside. Points on an enlarged box were added
- M3, second failure: the cluster was still meshed. Each voxel cast one beam however often it was seen. Beams are now weighted by return count
- M3, third failure: a sample 3.6 cm from the cluster's centre. Beams sampled every 2.5 cm skipped small tetrahedra next to the cluster (`labs/ch16/diag_m3.py`). Beams are now sampled every fifth of the point spacing. The criterion was never changed
- The first full run ran out of memory and was stopped. The squares are now scheduled against a memory budget
- An early rewrite that summed face crossings in portions gave a different mesh, because the face key overflowed 32 bits. With 64-bit keys the mesh is identical to the original's
- Open3D's Poisson printed "bad average roots: N" on 10 squares, N from 1 to 11. Each counted vertex moves by at most one finest cell, about 3 cm
- A second run from a clean copy of commit `1d565a3` reproduced all scores exactly

## One unit for points and meshes (`units`)

`labs/ch16/units.py`, records in `units/smoke` and `units/full`, scores every surface once with one vote per 5 cm voxel and once by area. Criteria were written before the first run, U1b after U1 had failed and before its own run. The run has not been repeated from a clean copy yet.

| Check | Demanded | Result | |
|---|---|---|---|
| U0 | the control's precision equal to `surfaces.json`, each mesh's within 0.002 from every fifth sample, all samples read | equal, at most 0.00007 off, all read | pass |
| U1 | on made-up surfaces of 36 m² the area weights add up to the area within 10 % for a plane, two layers 5 cm apart and a plane tilted by 45°, and ten isolated voxels count as ten | 36.5, 41.0 and 39.0 m², 10 | fail |
| U1b | the same more than 0.5 m from the border | ratios 1.000, 1.084, 1.039 | pass |

- U1 failed first with a radius of 10 cm (46.5 m² for two layers) and again with 20 cm. The border of the patch is the cause. At the rim of a thick wall the weights count both layers
- "The comparison does not depend on the unit" was to hold if every difference to the control kept its sign and its verdict. It does not hold. Trimmed Poisson is 0.016 (se 0.009) below the control as published, 0.025 (0.009) below with voxel votes and 0.048 (0.008) above by area. The other three stay below the control by at least 0.15 in every unit
- Expected was that trimmed Poisson loses more than 0.02 of precision when its samples become votes. It loses 0.009
- Of the control's voxels that miss the survey, 53 % lie 5 to 10 cm from it

## Pages written after the lab

- Engineering page, expectations that were wrong: the noise formula within 20 % at 20 and 40 neighbours (measured 24 % and 30 % above it); plates of 3 cm pushed out by more than 3 mm at 3.5 cm spacing (2.0 and 2.4 mm); a pose error of 2 cm raising the median normal error by less than 2° and costing less than 0.03 of precision (it tripled the error and cost 0.06)
- Expectations that held: precision and recall within 0.01 with 60 neighbours; triangles within 10 % from depth 10 to 11, and less than 8 times the cost per step; the trim chosen on held-out sweeps within one step of the survey's; a pose error of 5 cm costing more than 0.1 of precision
- The engineering page once gave a rule for thin plates in units of the point spacing. More plates did not follow it. At 3.5 cm spacing the error rises again between 1.2 and 1.4 spacings, and with cells coarser than the points it stays above 1 cm at three spacings. The page now shows these plates and gives no rule below two spacings
