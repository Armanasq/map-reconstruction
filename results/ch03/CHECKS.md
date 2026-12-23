# Chapter 3: run records

All values are in the JSON files of this folder. Limits were written before the run they judge, unless a change is listed.

| Check | Demanded | Came out |
|---|---|---|
| C1 (`crb`) | variance of total least squares over the Cramér-Rao bound within 0.9 to 1.1 on a square patch, N = 30 to 10,000 | pass |
| C2 (`crb`) | the same on strips of aspect 0.1 and 0.05, the bound growing as 1/aspect² within 10 % | pass |
| C3 (`crb`) | at 60° ordinary least squares biased by more than 5 standard errors, total least squares by less than 3 | pass, 118.6 and 1.1. The bias is 0.120°, within 1.5 standard errors of the attenuation formula |
| L1 (`lm`) | `lm()` and MINPACK within 1e-9 m on each of 1,000 caps | **failed**, 3.9e-9 m |
| L2 (`lm`) | algebraic sphere fit on a 30° cap too small by more than 5 standard errors and by more than the geometric fit's error | pass, -179.9 mm (standard error 0.5 mm) |
| G1, G2 (`graph`) | non-zeros of H, and of the factor without loop closures, equal to the hand counts | pass, 2,375 and 1,361 |
| G3 (`graph`) | SuperLU counts the same factor entries in each order | pass, after the correction below |
| R1 (`robust`) | reweighting and direct minimisation within 1e-6 rad and 1e-6 m | pass, after the correction below |
| R2 (`robust`) | Huber offset with 10 % one-sided outliers within 3 bound standard deviations (0.67 mm each) | **failed**, 3.44 mm |
| R2b, R2o (`fix_robust`) | biweight offset within 3 bound standard deviations of zero, and within 1 of the fit to the known inliers | pass, -0.16 mm against -0.08 mm |
| R3 (`robust`) | with 50 % outliers Huber off by more than 10 bound standard deviations, RANSAC with refit within 3 | pass, 116 mm and 1.46 mm |
| F1 (`fp32`) | direct difference in float32 within its rounding bound at every shift | pass |
| F2, F3 (`fp32`) | expanded formula off by more than 1 mm in the site frame and less than 0.1 mm at a local origin (medians) | pass, 10.7 mm and 0.014 mm |

## Causes of the failures

- L1: on the worst cap the problem is well conditioned, cond(J) = 11. `lm()` reaches a point where rounding the cost, a sum of 500 squares, costs about 3e-16, while the decrease still available is about 1.5e-16. Every later step is rejected and the cost repeats to the last digit, with the gradient at 3.5e-8. MINPACK uses another acceptance test and gets closer, but restarted 20 times from starts 1e-6 m apart it scatters by 1.7e-9 m itself. A stopping test on gradient or step was added to `lm()` and changes nothing here
- R2: Huber's loss limits the pull of an outlier and does not remove it. The influence function gives 3.64 mm for this set

Neither limit was changed.

## Corrections and changes

- C2 at first included a strip 2 cm wide with 2 cm noise. It was taken out before the first run, when a calculation showed that the bound cannot describe it. The row is reported without a limit, and its variance is 13.8 times the bound
- R1 failed on the first short run. BFGS with finite-difference gradients had stopped with "precision loss", 6.6 μrad from the reweighted answer. A Nelder-Mead restart from that point reached the reweighted normal with a lower objective. The direct minimiser now has the analytic gradient. The limit did not change
- G3 failed on the first run. Entries were counted where |L| > 1e-12, which gave 7,879 in time order against SuperLU's 32,591. An exact count of L != 0 and a symbolic elimination of the graph both gave SuperLU's numbers, and the exact count is now used
- Before the run of R3 we expected the Huber bias to level off near ks = 2.7 cm at 50 % outliers. It reached 116 mm. R3 itself does not depend on this
- The wall cell: the first rule asked for 1 m cells, and none was flat enough. With 0.5 m cells 41 qualify. The rule reads only the survey

The runs were repeated from clean copies of the code (commits `fa71885` and `907af8f`) with the same results.
