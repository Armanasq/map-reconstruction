# Chapter 32: run records

All values are in the JSON files of this folder.

## Lab (`mvg.smoke.json`, 3 pairs; `mvg.full.json`, 60 pairs, 20 to 676 s)
| Check, fixed before the first run | Small run | Full run |
|---|---|---|
| M1, synthetic scene exact to 1e-6 deg and 1e-9 m | pass, 3e-14 deg, 1.1e-13 m | pass, same |
| M2, rotation error below 0.5 deg and direction error below 5 deg (medians) | pass, 0.176 and 0.203 deg | pass, 0.125 and 0.255 deg |
| M3, median relative distance error below 5 % | pass, 3.3 % over 176 points | pass, 2.0 % over 3,779 points |
| M4, third image within 10 cm and 0.5 deg (medians) | pass, 2.2 cm and 0.442 deg | pass, 1.4 cm and 0.315 deg |

- The first small run **failed M4** with 0.566 deg and stays failed. The table shows the second small run, after the PnP threshold went from 2 to 12 px with the criterion unchanged
- An earlier start crashed on an empty set of agreeing points. Since then a failed PnP counts as an infinite error
- The full run took 3.0 hours and printed no warnings. PnP failed on 13 of the 60 pairs
- The geometry functions moved from `mvg.py` to `labs/ch32/geom.py` during the full run. The small run gives the same digits with the moved code
- Repeated from a clean clone of commit `971cc11`, small and full run: every number the same

## Cause of the M4 failure (`diag_m4.json`, `diag_m4_h1h2.json`, `diag_pnp2.json`)
- Five pairs. The triangulated points and the implementation are ruled out as causes; at 12 px no pair failed, at 2 px two did
- On one pair at 2 px: the reference pose has only 389 of 728 points within 2 px, and the best six-point sample, with 64, is a pose 14.0 m and 13.3 deg away. The rule of this test was written after a first look at the data, as the script says
- The threshold was not the whole cause (Section 32.7). Prediction before the run: with each sample refined on its own six points, at least ten of the 13 lost images come back. Held

## Images against the reference (Section 32.7)
- Prediction before the first run: in at least eight of ten places the distances from the images' own motion are nearer the LiDAR's than those from the reference's motion. Held, exactly at the limit (8 of 10)
