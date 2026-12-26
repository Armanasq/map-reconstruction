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

## Joint errors, and what a perfect search would give, 26 December (`joint/`)

Question: can B3 and B4 pass on generator 1 from the default start, with the data alone? Rules are in the docstrings of `labs/ch23/joint.py`, `diag_null.py`, `diag_wald.py`, `quick.py` and in the History of `batch.py`. B3 and B4 keep their definition and their result. B3J and B4J are new checks.

Correction: until this day the pages compared a fit's bound, which includes the prior and entropy of existence, with the firings' terms alone at the truth ("1,637 below", "101 above", "3,286 below"). On the same terms (`joint/bounds.json`, without the elements no firing reaches) the fits lie 371 below, 1,566 above and, in the full scene, 1,941 below the truth.

| Check | Result |
|:---|:---|
| Q1, Q1b, Q2: the compiled pass with threads (`quick.py`) equals `fast.py`, and its element steps and searches keep exact sums | pass. The searches were checked on 5 % of the elements |
| J0a, J0b: per-firing gradients against the E-pass and central differences, 3 x 3 blocks | pass on both scenes |
| J0c: the direction (b, c, all offsets) holds less than 1e-3 of the information on c | **fail**, 0.032 and 0.031 |
| Cause of J0c (`null.json`) | merged echoes: refuted (20 %); different angles inside a footprint: refuted (0.04 %); the 8 fixed foreground distances of the generator: supported (2,280 firings hold 82 %) |
| J2: miss of the incidence term within 3 joint se (0.54 mm; 0.07 mm with the rest held) | yes in every fit judged, at most 1.0 se |
| B3 from the true start, present code | first scene passes (fit of 17 December, noise count corrected), second scene **fails**, transmittances 86.3 % (99.3 % offsets, 90.1 % backscatters, existence 98.2 %) |
| B4 from the true start | passes on both scenes with the corrected noise count |
| H_wald: missed backscatters are values the likelihood allows | supported, 17 of 20 and 17 of 21 cost 4.5 or less; its control **failed**, 85 % and 88 % where 90 % were asked |
| H_fine: the search is caught between jumps closer than 1 cm | undecided: 267 of the 600 nats to the true-start fit won (44 %; supported above half, refuted below a quarter), 253 of them by the first search |

| Fit | B3J: offsets, backscatters, transmittances outside 3 joint se (allowed 6, 5, 2) | existence | B4J |
|:---|:---|---:|:---|
| first scene, default start of 17 December | 23, 49, 9 of 525, 332, 63 **fail** | 95.2 % | **fail**, clutter +3.2 |
| the same continued with the wider search | 16, 36, 7 **fail** | 96.0 % | pass |
| the same continued with the fine search (H_fine) | 12, 33, 7 **fail** | 96.0 % | pass |
| first scene, true start of 17 December | 7, 21, 0 **fail** | 98.3 % | pass |
| second scene, true start, 45 iterations | 4, 20, 0 of 536, 344, 55 **fail** | 98.2 % | pass |
| second scene, default start of 22 December (shared parameters only, elements not stored) | | 96.9 % | **fail**, noise +4.7 |
| second scene, default start, wide and fine search (the verdict) | 19, 52, 4 **fail** | 96.9 % | **fail**, noise +3.5 |

By the old checks the fit after the fine search fails B3 (97.2 %, 79.4 %, 69.1 %, existence 96.0 %) and passes B4 (largest miss -2.2, incidence term). It is the first fit from the data to pass B4. The search was developed on this scene.

The verdict run, second scene, nothing tried on it before (30 iterations from the default start, then 35 with both searches twice): B1 passes; B2 **fails** on 1 of 20 parameters (not traced); B3 **fails** (95.9 %, 76.0 %, 56.8 %, existence 96.9 %); B4 **fails** (incidence term -3.8, noise +3.7); B3J and B4J **fail**. Bound 71,594 against 70,613 at the truth and 72,143 from the true start. The full scene was not fitted again.

Answer: no. The search still loses 549, and even the fits from the true start fail B3J on both scenes and B3 on the second.

Cost, for Section 23.7: one pass with gradients over 57,600 firings 7.1 s on one core (0.12 ms per firing), one iteration of a fit near its end 70 s of processor time (1.2 ms per firing), on a machine loaded by other work. Region 1 of Chapter 25 has 79,123,216 beams: 60 iterations are 67 days of one core, 5.6 days of 12. The count of Chapter 25 took 249.5 s for the same beams (`results/ch25/passes/region1/passes.json`, four squares).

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
