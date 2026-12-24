# Chapter 36: run records

## Smoke runs (300 steps)
1. An attempt that stopped before any check, because gsplat could not find its build tools
2. G1 **failed**, largest difference 0.00388 where 0.001 was allowed. G2 **failed**, 6.25 m for a Gaussian at 5 m. Causes found with `labs/ch36/diag_g.py`: the library's cut at an alpha of 1/255, and a division by the opacity in the check that the library had already made. G1 stays failed as written. G1b, with the cut, was written after the test and passes
3. All checks but G1 pass, and the pictures are grey, 10.98 dB in sequence. The sparse points and the cameras used different axes. G3 was added
4. G1 fails as before, all others pass, 18.96 dB in sequence and 15.79 dB out of sequence

## Full run (`splat.full.json`, 5,000 steps, 71 s of training)
G1 fails as before. G1b, G2, G3 and N2 to N6 pass, no warnings. 24.77 dB in sequence, 18.64 dB out of sequence. Precision 0.108 and recall 0.087 at 5 cm.

Predictions written before the run:
- in sequence within 2 dB of splatfacto's 20.47 dB. **Failed**: 4.30 dB above
- out of sequence worse than in sequence. Held
- precision at 5 cm below 0.766. Held
- drawing at least ten times faster than Chapter 35's field. Not judged, because Chapter 35 did not record its time

## Pages (processor only)
| Part | Known answer | Result |
|---|---|---|
| projection of a cloud | covariance of projected random points | off by 0.47 % |
| the "over" rule | the same picture painted back to front | largest difference 1.4e-13 |
| derivatives of a cloud | finite differences | largest disagreement 7.4e-8 |
| depth of a flat cloud | ray meets plane | within 1e-7 mm |

Hands-on page and Section 36.3 (one stretch of wall, eight training photographs, photograph 820 and 3,089 LiDAR returns held back):

| Fit | Own photographs | Photograph 820 | Median depth error | Within 10 cm |
|---|---|---|---|---|
| 6,000 clouds on returns, 250 steps | 29.4 dB | 27.4 dB | 3.3 cm | 71 % |
| grown to 8,000, 500 steps | 32.0 dB | 28.6 dB | 4.6 cm | 61 % |
| 6,000 clouds, 500 steps | 31.5 dB | 28.6 dB | 4.5 cm | 63 % |
| Section 36.3, on returns, 300 steps | 29.9 dB | 27.4 dB | 3.4 cm | 65 % |
| Section 36.3, at random, 300 steps | 28.7 dB | 21.6 dB | 44.1 cm | 20 % |

The rule for adding clouds gave no gain on the unseen photograph over the same clouds fitted for as many steps, and none on a flat patch over the same number of clouds from the start.

## Repeats of Section 36.3 (`labs/ch36/repeats.py`, `repeats/`)
As for Chapter 35: the code of the page with other photographs held out and other seeds. The run of the page comes out as stored, no warnings.

| Held out | Seed | On returns | At random | Depth error | Depth error, random | No depth | Same returns, before and after the fit |
|---|---|---|---|---|---|---|---|
| 820 | 0 | 27.4 dB | 21.6 dB | 0.034 m | 0.441 m | 21 % | 0.017 to 0.037 m |
| 820 | 1 | 26.9 dB | 21.6 dB | 0.038 m | 0.394 m | 21 % | 0.016 to 0.038 m |
| 818 | 1 | 26.8 dB | 20.2 dB | 0.031 m | 0.480 m | 15 % | 0.014 to 0.032 m |
| 822 | 2 | 27.4 dB | 21.5 dB | 0.030 m | 0.544 m | 26 % | 0.017 to 0.031 m |

The last two columns belong to the start on returns. Predicted before the run: at least 3 dB and an error at least five times smaller in every run. Held, 5.3 to 6.6 dB and 10 to 18 times. The third row had been seen before.

Corrected after the independent check: the page compared the median error at the start (42 % of the returns have a depth) with that after the fit (79 %), which are different returns.

These fits were not repeated from a clean copy of the repository. The memory of the graphics card was not recorded.

## Time per pixel of Section 36.4

Until 23 December the page divided the time of the splats by all pixels of the photograph and the time of the field by the pixels inside the box, and gave a factor of five to ten. Both now draw the same 8,800 pixels. Fourteen repeats on a busy computer, field over splats: 4.9, 4.6, 4.3, 7.8, 7.1, 3.7, 4.9, 2.9, 5.4, 9.3, 5.7, 4.7, 4.0, 4.5; median 4.8.

The rectangle had to equal the same part of the whole picture to 1e-12. It differs by 5.8e-12: **failed**. The cause is rounding in the running sum of logarithms, which reaches 2 × 10⁴. With plain products the opacity agrees to 7e-15.

## Repeats of the full run (`full_runs.json`, `labs/ch36/spread.py`)
Eleven full runs from a clean copy of commit 971cc11, no warnings, every check with the verdict of the first run.

Rule written before the first three: the first run counts as repeated if all verdicts agree and each headline score lies within the 95 % prediction interval of the three (mean ± 4.97 standard deviations). All verdicts and all scores of the photographs do. Precision and recall at 10 cm do not (0.203 and 0.242 against 0.190 to 0.192 and 0.225 to 0.228): **failed**.

Test of the scoring: the model stored by the first run gets its published scores with today's code. The training made another model.

Rule written before eight more runs: chance is supported if one of them reaches a precision of 0.2034 at 10 cm, or if that value lies within 2.33 standard deviations of the mean of all 11. **Not supported**: the largest is 0.2006, and the first run lies 2.67 standard deviations above the mean of 0.1941. Code, settings, inputs, versions and the loss of the first step are the same. The cause is open. The pages give the mean and the spread of the 11 runs, and `splat.full.json` stays as the record of the first.
