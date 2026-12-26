# Chapter 23: checks and run records

None of the failed checks below has been waived. Chapter 25 was to depend on B3 and B4 and uses another model instead.

## Fits to data drawn from the model (generator 1), 150 iterations

| Check | Smoke: 3 positions, 57,600 firings | Full: 9 positions, 172,800 firings |
|:---|:---|:---|
| B1, the bound never falls | pass | pass |
| B2, gradients agree with central differences | pass, largest relative error 1e-8 | **fail**, 1 of 60 parameters |
| B3, 90 % of offsets, log backscatters and transmittances within 3 se, existence right for 95 % | **fail**, backscatter 77 %, transmittance 72 % | **fail**, backscatter 82 %, transmittance 49 % |
| B4, six shared parameters within 3 se | **fail**, clutter +3.3, range offset -3.01 (limit 3), incidence -6.5 | **fail**, clutter +5.2, incidence -6.5 |

From the true start (smoke): B1, B2, B3 pass, B4 fails (sigma -6.2). Bound 71,549 against 71,447 at the truth, 69,810 from the default start. B3 passes there because it allows 10 % outside 3 se. The counts outside are 11 of 576 offsets, 54 of 576 log backscatters and 7 of 123 transmittances, where correct Gaussian standard errors give 1.6, 1.6 and 0.3. Until 23 December the pages said that the standard errors could not be judged.

- B2, full run: element 2103, analytic gradient -47,942, central difference -32,707,220. In 10 of the 322 firings that reach it a sub-ray crosses a cell edge inside the difference; without them the two agree to 8e-11 relative (`diag_b2.full.json`). At d = 0 some sub-rays lie exactly on cell edges: moving every element of the smoke scene by 1e-6 m changed 86 of 164,883 sub-ray memberships (52 on the stone wall, 34 on the front hedge layer), and none at the true offsets (`diag_edge.py`). Why was not tested.
- B4, sigma: the estimate divided by all 33,019 echoes, although 1,080 had been used up by the fitted offsets. Corrected, sigma lies at -1.8 se (`fix/dof_*`).

## The repair of 22 December (`fix/`)

- Where the default fit loses its 1,738 against the true start: about 1,250 in beams through the hedge, much of the rest in ground elements more than 4 cm from their start.
- `relocate()` continued from the old fit: 69,810 to 71,147; clutter +3.3 to +0.8 se; incidence term -3.7; 79 % of backscatters and 69 % of transmittances within 3 se. B3 and B4 fail. B2 fails on one offset, analytic 982 against a quotient of -9.7 million, from one firing of 151. No sub-ray changes its cell there; which switch makes this second kind of jump was not found.
- The same continuation with the search every 15 iterations (`fix/continued_search_every_15.json`): 71,300; B1 and B2 pass, 96 %, 79 % and 70 % within 3 se (B3 fails), incidence term -4.0 (B4 fails). These two continued fits (-3.7, -4.0) are not quoted on the pages, which give the four fits from the default start: incidence term -6.5, -6.5, -5.8 and -6.9.
- A joint step of all brightnesses and transmittances gains nothing.
- Fresh fits with the wider search and the corrected noise count:

| Scene | Bound | B2 | Offsets, backscatters, transmittances within 3 se | Outside 3 se |
|:---|---:|:---|:---|:---|
| the one used so far | 70,750 | pass | 96 %, 77 %, 71 % | incidence -5.8 |
| a second scene | 71,139 | **fail** | 96 %, 76 %, 63 % | incidence -6.9, sigma +4.9, scale +3.5 |

On the second scene B2 fails on 1 of 20 parameters: two gradients differ by 1.2 % at a kink in the likelihood of one firing of 20, and agree to one part in a billion without it. The full scene was not fitted again.

## HELIOS++ (generator 2)

- H0, count of firings: pass after a correction of the pulse index across legs.
- H1, ranges by hand, 1.5 m / sin(-e): **fail**, ten lowest channels 3.4 to 7.2 mm short, median 5.9 mm. With bins of 0.05 ns instead of 0.25 ns still 4.8 mm. Stone wall at 9 to 12 m: 3.7 mm (4.6 mm with the finer bins), ground at 2 m 4.8 mm.
- The smoke fit: B1 and B2 pass. G1 to G4 replace B3 and B4 there, and all four **fail**. G1 (offsets: median below 5 mm, 90 % within 3 se): 5.9 mm, 35 %. G2 (existence right for 95 %): 94.5 %. G3 (transmittances of hedge and glass off by less than 0.10 in the median): 0.40. G4 (shared parameters): foreground 0.025 (limit 0.01) and incidence -6.5 mm (limit 5 mm) fail; noise 16.5 mm (15 mm within 20 %), clutter 0.0079 (limit 0.01), scale 3e-7 (limit 0.001) and range offset +3.1 mm (limit 5 mm) are within. The full scene was not fitted.

## The compiled E-step

- F1, equal to the Python reference to 1e-9 relative on all 57,600 smoke firings at the initial and the true parameters: pass (largest difference 0.002 of the tolerance). This is consistency between two versions, not proof that either is right.
- F2, log of the normal distribution against SciPy to 1e-12 relative: **fail** beyond x of about 37.7, where SciPy underflows to -0.0. F2b, added afterwards, against -erfc(x/sqrt 2)/2: pass.

## History of the search

- Shared halving replaced by three blocks. From the true start no offset step was ever accepted with one step length per block: 5 % of the element proposals lowered their own part of the bound. After one existence step the shared step was rejected at all 8 halvings, and the same steps judged element by element raised the bound by 10.5 (`labs/ch23/diag_block.py`).
- Starting only the elements, or only the shared parameters, at the truth: the elements decide which maximum is reached.
- Glass suspected as the cause: refuted (`diag_glass.py`). In one earlier run the 32 glass elements ended with a median existence of 2e-118.
- Decisions element by element raised the smoke bound from 35,934 to 69,810.
- The bound fell once by 1,108, in other runs by about 0.25: stale pass after the existence step, repaired.

## Runs

Full run: 6.8 h with 20 workers on a second machine (Python 3.12, numpy 2.5.5). Not repeated from a clean clone. File list in `README.md`.
