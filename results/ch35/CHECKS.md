# Chapter 35: run records

## Smoke run (300 steps, 3 test photographs per set, geometry from 20 training views)
N1 to N6 pass. 18.62 dB in sequence, 18.11 dB out of sequence. Three attempts before it had stopped, each mended in the code and repeated:
- a warning about a read-only image buffer
- photographs of different heights (534, 539 and 541 px, one per camera), which the code now pads
- a warning from converting a tensor that needed its derivative

N5 and N6 were added after the first smoke run, in which 3,553 of 177,625 depth points fell inside the survey's footprint, and after their values had been seen.

## Full run (`nerf.full.json`, 5,000 steps)
N1 to N6 pass, no warnings. 18.23 dB in sequence, 13.88 dB out of sequence. Precision 0.107 and recall 0.059 at 5 cm.

Predictions written before the run:
- in sequence within 2 dB of nerfacto's 21.10 dB. **Failed**: 2.87 dB below
- out of sequence worse than in sequence. Held
- precision at 5 cm below 0.766. Held

## Gap between training and test photographs (`labs/ch35/diag_gap.py`)
The scoring path is ruled out. Brightness needed a loss of more than 2 dB on training photographs and a gain of more than 2 dB on test photographs, and gave 1.57 and 2.24 dB, so it is not supported by that rule.

## Pages (processor only)
| Part | Known answer | Result |
|---|---|---|
| rendering sum | a slab in closed form | opacity exact to rounding, depth within 0.4 micrometres at 1,920 bins that fit the slab |
| rendering sum | a smooth density integrated by SciPy | off by 6.7e-6 at 320 bins |
| derivatives of the sum | finite differences | largest disagreement 2.5e-10 |
| ray, grid, softplus, sum and loss together | finite differences | largest disagreement 1.0e-8 |
| reading of a grid | SciPy's interpolator (`tests/test_render.py`) | within 1e-6 |
| PSNR and SSIM | scikit-image (`tests/test_render.py`) | within 1e-10 |

Hands-on page:
- limits set after a trial run: median error of the half depth with returns below 10 cm and at most a fifth of that without. Passed, 5.9 cm against 93 cm
- predicted before the run with 10 bins: own photographs within 3 dB of the run with 64 bins. **Failed**: 3.8 dB lower
- predicted before the same run: half depth off by more than 10 cm. Held, 14.9 cm
- first form of the test of `judge`: the plane was read as NaN and the expected PSNR was 0.26 dB off, because rays that leave the box through the ground never reach the plane. The expected values now contain those rays

## Repeats of the hands-on page (`labs/ch35/repeats.py`, `repeats/`)
Added after an independent check had pointed out that all numbers came from one photograph held out and one seed. The program takes the code of the page and changes these two. The run of the page itself has to come out as stored: it does, in the smoke and in the full run, no warnings.

| Held out | Seed | Photographs only | With returns | Half depth without | With |
|---|---|---|---|---|---|
| 820 | 0 | 17.9 dB | 23.2 dB | 0.930 m | 0.059 m |
| 820 | 1 | 18.0 dB | 23.2 dB | 0.942 m | 0.059 m |
| 818 | 1 | 14.2 dB | 23.2 dB | 0.996 m | 0.066 m |
| 822 | 2 | 18.5 dB | 23.9 dB | 1.022 m | 0.072 m |

Predicted before the run: at least 3 dB and an error at least five times smaller in every run. Held, 5.3 to 9.1 dB and 14 to 16 times. The third row had been seen before, in the independent check. All runs show the same stretch of wall.

## Longer bins and a wider window (Step 6 of the hands-on page, 23 December)
Until then the step blamed the depth error of 15 cm on the 10 bins alone, although the window of the LiDAR loss had grown with them. Rules were written before the runs, one seed, photograph 820 held out.

| Fit | Window | Half depth | Photograph 820 |
|---|---|---|---|
| 64 bins (the page's fit) | 0.10 m | 5.9 cm | 23.2 dB |
| 10 bins (the old step) | 0.67 m | 14.9 cm | 21.2 dB |
| 64 bins | 0.67 m | 18.8 cm | 23.2 dB |
| 10 bins; 51 % of the returns have no bin in their window | 0.10 m | 26.6 cm | 20.8 dB |
| 10 bins and 32 placed by a second pass | 0.10 m | 6.5 cm | 22.7 dB |
| 10 bins for the photographs, 64 for the returns | 0.10 m | 5.8 cm | 21.7 dB |
| photographs only, 10 bins | | 87.5 cm | 18.8 dB |

The window alone explains the error (rule: at least 12 cm with 64 bins). The second pass repairs it (rule: at most 7.5 cm). Not repeated with other seeds or photographs.

Not repeated from a clean copy of the repository. The Python environment of the lab was not rebuilt on a second machine.
