# 24. Range error and identifiability

Section 22.8 gave the reported range a systematic error with three terms: a scale $\kappa$, an offset $b$ and an incidence term $c$. A model can contain a parameter that no amount of data from a given walk can pin down. This chapter asks which of the three terms the walk can identify, and what they come to under the reference poses. Two of its predictions failed, and its first estimate was wrong for a reason that has nothing to do with lidar. Each of these says something about what the walk can and cannot reveal.

## 24.1 What separates the parameters

A parameter is identifiable from an experiment when different values of it predict different data. A practical version asks whether they predict sufficiently different data given the noise. The tool for that question is the Fisher information. For a linear model $y = X\beta + \varepsilon$ with noise variance $\sigma^2$ it is $X^\top X / \sigma^2$, and its inverse is the covariance of the least-squares estimate. If a column of $X$ is a combination of the others, the information is singular, and the data cannot separate the corresponding parameters at any sample size. If a column is only nearly a combination, the information is ill-conditioned and the estimates have large, strongly correlated errors.

For range error the columns come from geometry:

- the scale $\kappa$ multiplies the range, so it can be separated from the offset only if each surface is seen from a spread of ranges
- the incidence term multiplies $1/\cos\alpha - 1$, so it needs a spread of incidence angles on each surface
- backscatter and transmittance (Chapter 22) trade off for weak echoes: a faint return from a surface behind another can mean a dim back surface or a dense front one

These conditions are necessary. Whether they are sufficient depends on how the surfaces enter the model, as the next section shows.

## 24.2 Surfaces from the data, and the residual along the normal

The lab finds its surfaces in the returns, without the survey. The region of Chapter 20 is cut into 0.5 m voxels. A voxel becomes a patch if its returns are planar: at least 50 of them, a thickness (the smallest principal standard deviation) below 1.5 cm, and both in-plane spreads above 10 cm. Each patch has a normal $\mathbf n$ and a centre $\mathbf c_s$.

A return $i$ on patch $s$ was measured from origin $\mathbf o_i$ along unit direction $\mathbf u_i$ at range $\rho_i$. If its range is off by $e_i$, the point lies $e_i$ along the beam from the true surface, so its distance from the patch plane is $e_i\, (\mathbf n \cdot \mathbf u_i)$. With $e_i = \kappa \rho_i + b + c\,(1/|\mathbf n \cdot \mathbf u_i| - 1)$,

$$
y_i = \mathbf n \cdot (\mathbf p_i - \mathbf c_s) = h_s + (\mathbf n \cdot \mathbf u_i)\,\big(\kappa \rho_i + b + c\,(1/|\mathbf n \cdot \mathbf u_i| - 1)\big) + \varepsilon_i,
$$

where $h_s$ is a free offset per patch. It is needed because the patch's own position was fitted from the same returns.

The incidence term has a property worth deriving. Write $\nu = \mathbf n \cdot \mathbf u$. Then $\nu\,(1/|\nu| - 1) = \operatorname{sign}\nu - \nu$. A patch is seen from one side only, so $\operatorname{sign}\nu$ is the same for all its returns, and the patch offset $h_s$ absorbs it. What remains is $-c\,\nu$, the offset term's column with the sign reversed. The three-term design therefore has rank two: from patch residuals the data identify $\kappa$ and the difference $b - c$, and nothing else. The lab found this when its first smoke run stopped on a singular matrix. It had predicted that all three terms would be identifiable.

One exception to "a patch is seen from one side only" turned up in the full region: a single patch of 4,283 returns, a thin object seen from both sides. There $\operatorname{sign}\nu$ changes within the patch and a single offset cannot absorb it. The lab gives every patch one offset per side, and a cause test (`diag_sides.py`) confirmed that this restores the exact recovery of a noise-free synthetic truth, to $3\times10^{-17}$.

The degeneracy belongs to this form of the incidence term combined with free patch offsets, not to incidence effects in general. A term that is not exactly linear in $1/\cos\alpha$ would not cancel this way. Separating $b$ from $c$ with this form needs surfaces whose offsets are known, which is what the survey provides. Using it here would make the survey a calibration input, which the course forbids (Section 24.4).

## 24.3 A regressor that carries the noise

The first version of the lab put the measured range $\rho_i$ in the scale column. A known-answer test passed: it built $y$ from the model with the real geometry and noise added to $y$, and recovered $\kappa = -0.002$ within its standard error. The real data then gave $\kappa = 0.016$. That is 16 cm of error at 10 m, which Chapter 6's comparison with the survey rules out.

Four cause tests followed, each with its decision rule written before it ran. Pose error between visits was not the cause: the smoke region has 1,654 patch visits for 1,641 patches, so almost no patch is seen twice. The patch's fitted tilt was not either: it holds 2 % of the variance of the design columns. The third test went through the whole pipeline. It moved every return onto its fitted plane, added a known range error and noise along the return's own beam, refitted the planes and ran the fit. With a true $\kappa$ of $-0.002$ it returned $+0.0068$.

The cause is a textbook one. The measured range is $\rho_i = \rho^\ast_i + e_i$, and the same $e_i$ enters the response as $\nu_i e_i$. The regressor $\nu_i\rho_i$ is therefore correlated with the error, and least squares is biased by about

$$
\Delta\kappa \approx \frac{\sum_i \nu_i^2 \sigma^2 (1 - 1/m_s)}{\sum_i (\nu_i\rho_i - \overline{\nu\rho}_s)^2},
$$

where $m_s$ is the number of returns on the patch. For the smoke region at $\sigma = 1.5$ cm this predicts $+0.00878$. The pipeline test observed $+0.00880$. The denominator is small because a 0.5 m patch spans only a few centimetres of range during one visit, so a little noise in the regressor goes a long way.

The fix replaces the measured range with the range to the fitted plane along the same beam, $\rho^{\text{plane}}_i = \mathbf n\cdot(\mathbf c_s - \mathbf o_i)/(\mathbf n\cdot\mathbf u_i)$. That range carries only the patch's averaged noise. In the pipeline test it recovered $\kappa = -0.00202$. A sub-millimetre miss in $b - c$ remained, and a fourth test traced it to the refit of the planes from the moved returns. Without the refit the fit is exact to $10^{-17}$.

The first known-answer test passed because it skipped the step that creates the bias: it added noise to $y$ but never to the range. A known answer is only a check on the steps it passes through.

## 24.4 Fixed poses and free poses

Under the reference poses, the trajectory is treated as exact. Any error in it then appears in the residuals. Suppose a patch is seen from 3 m early in the walk and from 8 m later, and the trajectory has drifted by 1 cm between the two visits. The residuals then change with range, and the fit attributes that change to $\kappa$.

When the poses are free, each sweep has six more parameters: a translation and a rotation. A translation moves every return of the sweep by the same vector, so it changes $y_i$ by $\mathbf n \cdot \delta\mathbf t$. A small rotation $\boldsymbol\omega$ about the sensor changes it by $\boldsymbol\omega \cdot ((\mathbf p_i - \mathbf o_i) \times \mathbf n)$. The variance inflation of a term is the factor by which its variance grows when these columns are added. The lab computes it by projecting each term's column onto the patch offsets alone, and then onto the patch offsets and every sweep's pose columns. The inflation is the ratio of the two residual sums of squares.

On the full region, 19.1 million returns on 3,379 patch sides, the fixed-pose estimates are

| term | estimate | standard error |
|---|---|---|
| scale $\kappa$ | 0.0010 | 0.0004 |
| $b - c$ | 3.66 cm | 0.03 cm |

with a residual standard deviation along the normal of 1.02 cm. The standard errors come from a bootstrap over patches (200 resamples), so they allow for errors shared within a patch. A scale of 0.0010 is 1 cm at 10 m and lies 2.4 standard errors from zero. The two columns are nearly orthogonal after the patch offsets are removed: the condition number of the scaled design is 1.03.

With every sweep's pose free, on a sample of 2 million returns from 3,344 sweeps, the variance of $\kappa$ grows 3,752-fold. Its standard error grows 61-fold, to about 2.6 % of range, so the scale is not identifiable at all. The variance of $b - c$ grows only 3.1-fold. The lab had predicted that both would grow more than tenfold. The scale part came true by a wide margin, and the offset part failed.

The scale is lost because a small rotation of the sensor looks like a scale error. A rotation $\boldsymbol\omega$ moves a return at range $\rho$ along $\mathbf u$ by $\rho\,\boldsymbol\omega\times\mathbf u$, which is proportional to range, as a scale error is. The offset survives because no pose change reproduces it: an offset moves every return of a sweep by the same distance along its own beam, and the beams of one sweep point in every direction. A rigid motion cannot do that. The practical rule is that a scale error cannot be calibrated from a trajectory that was itself estimated from the same returns, while a range offset can.

## 24.5 Separation distance and footprint

The outline asked for the receiver's separation distance and the footprint to be calibrated from depth edges whose true gap the survey gives. That would make the survey an input to a tuning step, and the course uses the survey only for evaluation. So this chapter uses the recording alone. Chapter 22 measured the separations of the two echoes of a slot over every sweep. One pair in 100,000 is closer than 0.23 m, and one in 1,000 is closer than 0.58 m. The onset near 0.3 m fits a pulse standard deviation of about 0.15 m, since two equal pulses merge below twice their standard deviation. The slow rise to a plateau at 1.1 m is what unequal pulse heights produce, because a weak pulse next to a strong one merges at larger separations.

The footprint broadens a merged echo in the same way a longer pulse does, so echo separations alone cannot tell the two apart. Something else must break the tie, such as the spread of single echoes from a flat surface at grazing incidence, where the footprint is stretched and the pulse is not. This chapter does not attempt that calibration.

## 24.6 Comparison with the survey

Chapter 6 measured the total range error against the survey directly: about +2.0 cm at 2–4 m (the return lands behind the surface), close to zero between 4 and 15 m, and −3.2 cm beyond 25 m. The fit here predicts the part it can identify, $\kappa\rho + b - c$, as 3.9 cm at 2–4 m, 4.2 cm at 4–15 m and 7.4 cm beyond 25 m, where only 349 returns fall on patches. The unknown remainder $c/\cos\alpha$ is missing from these numbers, so they are not directly comparable. The trend is: Chapter 6's error falls by about 5 cm from near to far, and the fit's rises by 3.5 cm.

The disagreement in trend is not explained here. Three differences are known. The reference poses were registered to the survey, so Chapter 6's residuals contain what is left of that registration. Chapter 6's patches are surveyed surfaces, while this chapter's are planar voxels found in the returns. And the scale here is identified from small range spreads, since a 0.5 m patch spans only a few centimetres of range within one visit. The comparison is a consistency check, not a confirmation, and here the check is not met. The survey was not read in this chapter. Its only role is through Chapter 6's published numbers.

## The lab

`labs/ch24/rangeerr.py` reads Chapter 20's region: the 2 × 2 block of 25 m squares with the most returns, duplicates removed. On first use it cuts the region's returns out of Chapter 20's chunks one chunk at a time and caches them (2.07 GB for 73.9 million returns, 28 bytes each). The fits then run on any machine without the 21 GB of chunks.

```bash
python -W error -m labs.ch24.rangeerr runs --smoke      # smoke run, Chapter 20's smoke region
python -W error -m labs.ch24.rangeerr runs              # full run
python -W error -m labs.ch24.diag_eiv runs              # cause tests: diag_pose, diag_plane, diag_eiv, diag_refit, diag_sides
```

The script finds the planar patches and fits $\kappa$ and $b - c$ with one offset per patch and side. It bootstraps the standard errors over patches and computes the free-pose variance inflation. The inflation needs the projection of each design column onto 6 pose parameters for each of 3,344 sweeps. The lab removes the offsets by centring within each patch side, which is exact because they are indicator columns, and solves the remaining 20,064 × 20,064 normal equations with rank-revealing QR. Iterative least squares (LSQR) gave the same numbers on the smoke region to $3\times10^{-14}$, but did not finish on the full region in 15 minutes. The dense solve took 15.

The checks were written before the runs:

- C1: the three-term design can be fitted. It failed, and stays failed, because the design has rank two (Section 24.2)
- C1b: a synthetic response built on the real geometry recovers $\kappa$ and $b - c$ within 3 standard errors
- C1c: the known answer through the whole pipeline, with returns moved onto their planes, range error and noise added along each beam and the planes refitted. $\kappa$ must be within 3 standard errors and $b - c$ within 1 mm
- C2: returns on patches, plus grazing returns, plus returns elsewhere, equal the region's returns

The full run took 16 minutes and peaked at 18.8 GB. Cutting out the region took another 5 minutes and peaked at 6.5 GB. The cause tests take 1–2 minutes each, at about 10 GB.

## Exercises

1. Show that $\nu\,(1/|\nu| - 1) = \operatorname{sign}\nu - \nu$, and explain why that makes $b$ and $c$ inseparable when every patch has a free offset.

   *Answer: $\nu/|\nu| = \operatorname{sign}\nu$. On a patch seen from one side the first term is a constant that the offset absorbs, and the second is the offset column $\nu$ times $-c$. Only $b - c$ enters the fit.*

2. A patch at 5 m is seen during one visit at ranges with a standard deviation of 5 cm, with range noise of 1.5 cm. Estimate the errors-in-variables bias of $\kappa$ if the measured range is the regressor.

   *Answer: $\Delta\kappa \approx \sigma^2 / \operatorname{var}\rho = 0.015^2 / 0.05^2 = 0.09$. That is 9 % of range, from noise alone. Pooling many patches helps only through their spread of range.*

3. Show that a small rotation $\boldsymbol\omega$ of the sensor changes the residual of a return at range $\rho$ by an amount proportional to $\rho$.

   *Answer: the return moves by $\boldsymbol\omega \times \rho\mathbf u$, so its distance along the normal changes by $\rho\,\mathbf n\cdot(\boldsymbol\omega\times\mathbf u)$. For fixed directions this is linear in $\rho$, like $\kappa\rho\,\nu$.*

4. A thin board 2 cm thick is seen from both sides. Could its two sides separate $b$ from $c$?

   *Answer: in principle yes. With one offset for the board, the incidence term contributes $+c$ on one side and $-c$ on the other, a jump of $2c$. In practice the jump also contains the board's thickness, 2 cm here, so $c$ is known only as well as the thickness is.*

5. Which measurement, other than the survey, would identify $b$ and $c$ separately?

   *Answer: any surface whose position along its normal is known independently of the lidar. Examples are a target measured with a total station, or two faces whose separation is known, such as the 2 cm board of exercise 4 measured with calipers. Without such knowledge every offset is free and only $b - c$ remains.*

## References

- Fuller, W. A. (1987). *Measurement Error Models*. Wiley
- Frisch, R., Waugh, F. V. (1933). Partial time regressions as compared with individual trends. *Econometrica* 1(4), 387–401
- Rothenberg, T. J. (1971). Identification in parametric models. *Econometrica* 39(3), 577–591

## State of this chapter

Smoke run (Chapter 20's smoke region, 1.25 million returns, 1,641 patches): C1 FAIL, kept, cause shown by the singular values (the smallest is $3\times10^{-15}$ of the largest); C1b, C1c and C2 PASS. The full run gives the same verdicts: C1 FAIL; C1b PASS ($\kappa$ −0.00204 ± 0.00002, $b - c$ 10.02 mm); C1c PASS ($\kappa$ −0.00200, $b - c$ 10.03 mm); C2 PASS (19,128,885 + 418,581 + 54,311,939 = 73,859,405). No warnings.

Predictions: three terms identifiable under fixed poses FAILED (rank two). Both $\kappa$ and $b - c$ inflated more than tenfold under free poses FAILED ($\kappa$ 3,752-fold, $b - c$ 3.1-fold). Answerability (standard error of $b - c$ below 3 mm): met, at 0.3 mm.

History. The first smoke run stopped on a singular matrix (Section 24.2). The second gave $\kappa = 0.016$. Four cause tests followed, each with its rule written before running:

- `diag_pose.py`, pose error between visits: not supported
- `diag_plane.py`, missing tilt nuisance: not supported
- `diag_eiv.py`, errors in variables: not supported as written on the smoke region, where E1 and E2 missed $b - c$ by 0.2 and 0.5 mm, and supported on the full region. Its prediction of the bias matched to within 1 %
- `diag_refit.py`, plane refit: supported on the smoke region. On the full region F1 missed its $10^{-9}$ criterion by $5\times10^{-7}$, and F2 missed because its target was the smoke run's 0.21 mm (the full run's miss is 0.079 mm). Both stay failed

`diag_sides.py` traced the full-region F1 miss to the one two-sided patch (supported). After these tests the regressor became the range to the fitted plane, the offsets became one per patch and side, and C1c was added before the next run. The free-pose step changed from LSQR to the dense solve after the first full run did not finish.

The calibration of the separation distance and footprint that the outline asks for in 24.4 is not done. The outline's method would read the survey for tuning, and the recording alone cannot separate the two (Section 24.5).

The full run was made on a second machine with numpy 2.5.5 and Python 3.12, from the cached region, whose sha256 is `9aa0b279…6bb87f`. The smoke runs of all six scripts there gave output identical byte for byte to the course machine's (numpy 2.4.6, Python 3.11). The one exception is the free-pose ratio, which differs by $6\times10^{-13}$ because the linear-algebra library used a different thread count.

Re-run from a clean clone of commit `be2249e`. The region was cut again from Chapter 20's chunks on the course machine, and both caches had the same sha256 as before. All twelve smoke and full result files of the six scripts were identical byte for byte, and the run records show `dirty: false`. All 86 tests pass with warnings as errors. The records in `results/ch24` are those of the clean clone.
