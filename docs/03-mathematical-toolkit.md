# 3. Mathematical toolkit

This chapter holds the mathematics the rest of the course leans on, and only that. Each tool is tried on a problem with a known answer before it touches Keble College data, and some of the known answers turned out to be wrong in instructive ways. Two of the criteria written before the runs failed (R2 in Section 3.5 and L1 in Section 3.4). Both failures are published with the test that found their cause. The table says where each tool is needed again.

| Section | Used in |
|---|---|
| 3.1 SVD, pseudo-inverse, conditioning | normals by PCA (5), registration (27), multi-view geometry (32) |
| 3.2 weighted and total least squares, residuals | the TSDF running average (18), EM and weighted least squares (21) |
| 3.3 Fisher information, Cramér–Rao bound | error against observation count (20), identifiability and condition numbers (24) |
| 3.4 Gauss–Newton, Levenberg–Marquardt, sparsity | the batch implementation (23), refining a trajectory (31), pose graphs (30), bundle adjustment (33) |
| 3.5 M-estimators, IRLS, RANSAC | the Huber TSDF (20, 25), global registration (27), false loop closures (30), RANSAC for images (32) |
| 3.6 floating point | nearest neighbours at scale (5), mapping a whole site (39) |

## 3.1 Linear algebra for geometry

Every matrix $A \in \mathbb R^{m\times n}$ factors as

$$A = U\Sigma V^\top,$$

with orthonormal $U$ and $V$ and the singular values $\sigma_1 \ge \dots \ge \sigma_n \ge 0$ on the diagonal of $\Sigma$. For a symmetric positive semi-definite matrix such as a scatter matrix $C = A^\top A$, the eigendecomposition is the same object: $C = V\Sigma^2V^\top$. The course uses this in one form more than any other. Centre $N$ points, stack them as the rows of $A$, and the right singular vector with the smallest singular value is the normal of the best-fitting plane in the sense of perpendicular distance. Chapter 5 estimates normals this way and Section 3.2 shows why it is the right plane.

The pseudo-inverse $A^+ = V\Sigma^+U^\top$ inverts the non-zero singular values and leaves the zero ones at zero. $x = A^+b$ is the least-squares solution of $Ax \approx b$ with the smallest norm. When $A$ has a null direction, the data say nothing about $x$ along it, and $A^+$ answers "nothing" there instead of a large arbitrary number.

The condition number $\kappa(A) = \sigma_1/\sigma_n$ measures how far $A$ is from having such a direction. A relative error $\epsilon$ in the data can become a relative error of up to about $\kappa\,\epsilon$ in the solution. Double precision has $\epsilon = 2.2\times10^{-16}$, so a matrix with $\kappa$ near $1/\epsilon = 4.5\times10^{15}$ is singular for practical purposes. Section 3.4 ends at one: a sphere fit that drifted to a plane, where the Jacobian has $\kappa(J) = 1.5\times10^{11}$ and its null direction $(0, 0, 0.71, 0.71)$ moves the centre and the radius together.

Conditioning also has a geometric reading. In the plane lab of Section 3.3, a patch 2 m by 10 cm has a scatter matrix whose two in-plane eigenvalues differ by a factor of 99.5, and the tilt about the long axis is a hundred times less certain in variance than on a square.

## 3.2 Least squares

The linear problem $\min_x \lVert Ax - b\rVert^2$ has the normal equations $A^\top A\,x = A^\top b$. Forming $A^\top A$ squares the condition number. A QR factorisation $A = QR$ solves $Rx = Q^\top b$ instead, which works with $\kappa(A)$. For the small, well-conditioned problems of this chapter both give the same digits. For the sphere at the end of Section 3.4 they would not: $\kappa(J)^2 = 2.2\times10^{22}$ is far beyond $1/\epsilon$.

With independent errors of different size, weight each row by the inverse of its variance: $\min_x (Ax-b)^\top W (Ax-b)$ with $W = \Sigma^{-1}$. Chapter 18 shows that the running average of a TSDF is exactly this estimate.

**Which least squares.** Regressing height on position, $z \approx a u + c$, treats $u$ as exact. A LiDAR point has noise in all three coordinates, and on a steep plane the error in $u$ is not small. Total least squares minimises the perpendicular distances and treats every coordinate alike, which is the plane of Section 3.1. The difference is measurable. On a plane tilted by 60°, 1,000 points with 2 cm noise and 4,000 trials, ordinary least squares returned a tilt 0.120° too low, 118.6 standard errors from zero. Total least squares was 1.1 standard errors from zero (check C3 in `labs/ch03/crb.py`).

The ordinary fit's error has a closed form, which makes it a known answer. Noise of variance $\sigma^2$ in the regressor shrinks the fitted slope by $\lambda = \operatorname{var}(x)/(\operatorname{var}(x)+\sigma^2)$. Here $x = u\cos 60°$ with $u$ uniform on $[-1, 1]$ m, so $\operatorname{var}(x) = 0.0833$ m², $\lambda = 0.99522$, and the slope $\tan 60° = 1.732$ drops by 0.00827. A change $\delta$ in slope $b$ turns the plane by $\delta/(1+b^2)$, which gives −2.07 mrad. The simulation measured −2.09 ± 0.02 mrad.

### What the residuals tell you

A fit always returns parameters. The residuals say whether the model behind it holds. Figure 3.1 takes 7,127 LiDAR returns from a 0.5 m square of the façade of Figure 1.2. The cell was picked from the survey alone, before any return was looked at: of the 41 cells whose survey points lie on a plane within 4 mm RMS, it is the one the LiDAR saw most often. Its 197 survey points fit a plane with an RMS of 1.7 mm. The residuals are the signed distances of the returns from that survey plane.

<figure class="plate">
<!-- generated:fig3-1-chart -->
<svg class="chart" viewBox="0 0 640 300" role="img" aria-labelledby="f31t f31d">
<title id="f31t">Residuals of LiDAR returns from a plane fitted to a surveyed wall cell</title>
<desc id="f31d">Histogram of 7,127 residuals in 1 cm bins, count on a logarithmic axis. The peak sits at -2.6 cm. The dashed curve is a Gaussian with the same median and robust scale (1.76 cm); the histogram has far more returns than the curve beyond about 6 cm on either side, and a longer tail on the positive side. Values in the table below.</desc>
<line class="grid" x1="52" x2="490" y1="244.0" y2="244.0"/><text class="tick" x="44" y="248.0" text-anchor="end">1</text>
<line class="grid" x1="52" x2="490" y1="179.6" y2="179.6"/><text class="tick" x="44" y="183.6" text-anchor="end">10</text>
<line class="grid" x1="52" x2="490" y1="115.2" y2="115.2"/><text class="tick" x="44" y="119.2" text-anchor="end">100</text>
<line class="grid" x1="52" x2="490" y1="50.7" y2="50.7"/><text class="tick" x="44" y="54.7" text-anchor="end">1,000</text>
<text class="tick" x="44" y="14" text-anchor="end">returns</text>
<text class="tick" x="52.0" y="272" text-anchor="middle">−30</text>
<text class="tick" x="125.0" y="272" text-anchor="middle">−20</text>
<text class="tick" x="198.0" y="272" text-anchor="middle">−10</text>
<text class="tick" x="271.0" y="272" text-anchor="middle">0</text>
<text class="tick" x="344.0" y="272" text-anchor="middle">+10</text>
<text class="tick" x="417.0" y="272" text-anchor="middle">+20</text>
<text class="tick" x="490.0" y="272" text-anchor="middle">+30</text>
<text class="tick" x="271.0" y="292" text-anchor="middle">signed distance from the survey plane (cm), positive towards the quadrangle</text>
<rect class="bar s1" x="140.6" y="224.6" width="5.3" height="29.4"><title>−18 to −17 cm: 2 returns</title></rect>
<rect class="bar s1" x="155.2" y="244.0" width="5.3" height="10.0"><title>−16 to −15 cm: 1 returns</title></rect>
<rect class="bar s1" x="162.5" y="205.2" width="5.3" height="48.8"><title>−15 to −14 cm: 4 returns</title></rect>
<rect class="bar s1" x="169.8" y="205.2" width="5.3" height="48.8"><title>−14 to −13 cm: 4 returns</title></rect>
<rect class="bar s1" x="177.1" y="213.3" width="5.3" height="40.7"><title>−13 to −12 cm: 3 returns</title></rect>
<rect class="bar s1" x="184.4" y="224.6" width="5.3" height="29.4"><title>−12 to −11 cm: 2 returns</title></rect>
<rect class="bar s1" x="191.7" y="166.4" width="5.3" height="87.6"><title>−11 to −10 cm: 16 returns</title></rect>
<rect class="bar s1" x="199.0" y="205.2" width="5.3" height="48.8"><title>−10 to −9 cm: 4 returns</title></rect>
<rect class="bar s1" x="206.3" y="179.6" width="5.3" height="74.4"><title>−9 to −8 cm: 10 returns</title></rect>
<rect class="bar s1" x="213.6" y="149.8" width="5.3" height="104.2"><title>−8 to −7 cm: 29 returns</title></rect>
<rect class="bar s1" x="220.9" y="122.5" width="5.3" height="131.5"><title>−7 to −6 cm: 77 returns</title></rect>
<rect class="bar s1" x="228.2" y="81.3" width="5.3" height="172.7"><title>−6 to −5 cm: 335 returns</title></rect>
<rect class="bar s1" x="235.5" y="54.1" width="5.3" height="199.9"><title>−5 to −4 cm: 887 returns</title></rect>
<rect class="bar s1" x="242.8" y="38.9" width="5.3" height="215.1"><title>−4 to −3 cm: 1,528 returns</title></rect>
<rect class="bar s1" x="250.1" y="38.2" width="5.3" height="215.8"><title>−3 to −2 cm: 1,565 returns</title></rect>
<rect class="bar s1" x="257.4" y="46.3" width="5.3" height="207.7"><title>−2 to −1 cm: 1,173 returns</title></rect>
<rect class="bar s1" x="264.7" y="64.7" width="5.3" height="189.3"><title>−1 to +0 cm: 608 returns</title></rect>
<rect class="bar s1" x="272.0" y="85.0" width="5.3" height="169.0"><title>+0 to +1 cm: 294 returns</title></rect>
<rect class="bar s1" x="279.3" y="105.2" width="5.3" height="148.8"><title>+1 to +2 cm: 143 returns</title></rect>
<rect class="bar s1" x="286.6" y="114.6" width="5.3" height="139.4"><title>+2 to +3 cm: 102 returns</title></rect>
<rect class="bar s1" x="293.9" y="119.7" width="5.3" height="134.3"><title>+3 to +4 cm: 85 returns</title></rect>
<rect class="bar s1" x="301.2" y="127.7" width="5.3" height="126.3"><title>+4 to +5 cm: 64 returns</title></rect>
<rect class="bar s1" x="308.5" y="136.9" width="5.3" height="117.1"><title>+5 to +6 cm: 46 returns</title></rect>
<rect class="bar s1" x="315.8" y="141.5" width="5.3" height="112.5"><title>+6 to +7 cm: 39 returns</title></rect>
<rect class="bar s1" x="323.1" y="155.1" width="5.3" height="98.9"><title>+7 to +8 cm: 24 returns</title></rect>
<rect class="bar s1" x="330.4" y="166.4" width="5.3" height="87.6"><title>+8 to +9 cm: 16 returns</title></rect>
<rect class="bar s1" x="337.7" y="166.4" width="5.3" height="87.6"><title>+9 to +10 cm: 16 returns</title></rect>
<rect class="bar s1" x="345.0" y="185.8" width="5.3" height="68.2"><title>+10 to +11 cm: 8 returns</title></rect>
<rect class="bar s1" x="352.3" y="172.3" width="5.3" height="81.7"><title>+11 to +12 cm: 13 returns</title></rect>
<rect class="bar s1" x="359.6" y="199.0" width="5.3" height="55.0"><title>+12 to +13 cm: 5 returns</title></rect>
<rect class="bar s1" x="366.9" y="185.8" width="5.3" height="68.2"><title>+13 to +14 cm: 8 returns</title></rect>
<rect class="bar s1" x="374.2" y="213.3" width="5.3" height="40.7"><title>+14 to +15 cm: 3 returns</title></rect>
<rect class="bar s1" x="381.5" y="213.3" width="5.3" height="40.7"><title>+15 to +16 cm: 3 returns</title></rect>
<rect class="bar s1" x="388.8" y="213.3" width="5.3" height="40.7"><title>+16 to +17 cm: 3 returns</title></rect>
<rect class="bar s1" x="403.4" y="244.0" width="5.3" height="10.0"><title>+18 to +19 cm: 1 returns</title></rect>
<rect class="bar s1" x="425.3" y="224.6" width="5.3" height="29.4"><title>+21 to +22 cm: 2 returns</title></rect>
<rect class="bar s1" x="439.9" y="244.0" width="5.3" height="10.0"><title>+23 to +24 cm: 1 returns</title></rect>
<rect class="bar s1" x="469.1" y="244.0" width="5.3" height="10.0"><title>+27 to +28 cm: 1 returns</title></rect>
<polyline class="ref" points="201.7,252.0 202.4,245.9 203.1,239.8 203.8,233.8 204.6,227.9 205.3,222.1 206.0,216.4 206.8,210.8 207.5,205.2 208.2,199.8 208.9,194.4 209.7,189.1 210.4,184.0 211.1,178.9 211.9,173.9 212.6,169.0 213.3,164.2 214.1,159.4 214.8,154.8 215.5,150.2 216.2,145.8 217.0,141.4 217.7,137.1 218.4,132.9 219.2,128.9 219.9,124.8 220.6,120.9 221.4,117.1 222.1,113.4 222.8,109.7 223.6,106.1 224.3,102.7 225.0,99.3 225.7,96.0 226.5,92.8 227.2,89.7 227.9,86.7 228.7,83.7 229.4,80.9 230.1,78.1 230.8,75.5 231.6,72.9 232.3,70.4 233.0,68.0 233.8,65.7 234.5,63.5 235.2,61.4 236.0,59.4 236.7,57.4 237.4,55.6 238.2,53.8 238.9,52.1 239.6,50.6 240.3,49.1 241.1,47.7 241.8,46.3 242.5,45.1 243.3,44.0 244.0,42.9 244.7,42.0 245.4,41.1 246.2,40.4 246.9,39.7 247.6,39.1 248.4,38.6 249.1,38.2 249.8,37.8 250.6,37.6 251.3,37.4 252.0,37.4 252.8,37.4 253.5,37.6 254.2,37.8 254.9,38.1 255.7,38.5 256.4,38.9 257.1,39.5 257.9,40.2 258.6,40.9 259.3,41.8 260.1,42.7 260.8,43.7 261.5,44.8 262.2,46.0 263.0,47.3 263.7,48.7 264.4,50.2 265.2,51.8 265.9,53.4 266.6,55.1 267.4,57.0 268.1,58.9 268.8,60.9 269.5,63.0 270.3,65.2 271.0,67.5 271.7,69.9 272.5,72.3 273.2,74.9 273.9,77.5 274.6,80.2 275.4,83.1 276.1,86.0 276.8,89.0 277.6,92.1 278.3,95.2 279.0,98.5 279.8,101.9 280.5,105.3 281.2,108.8 281.9,112.5 282.7,116.2 283.4,120.0 284.1,123.9 284.9,127.9 285.6,132.0 286.3,136.1 287.1,140.4 287.8,144.7 288.5,149.2 289.2,153.7 290.0,158.3 290.7,163.0 291.4,167.8 292.2,172.7 292.9,177.7 293.6,182.7 294.4,187.9 295.1,193.1 295.8,198.5 296.6,203.9 297.3,209.4 298.0,215.0 298.7,220.7 299.5,226.5 300.2,232.4 300.9,238.3 301.7,244.4 302.4,250.5"/>
<line class="ref dotted" x1="271.0" x2="271.0" y1="20" y2="254.0"/>
<line class="ref" x1="498" x2="512" y1="84.4" y2="84.4"/><text class="lab" x="518" y="88.4">Gaussian, same</text><text class="lab" x="518" y="102.4">median and MAD</text>
<rect class="bar s1" x="498" y="142.9" width="14" height="10"/><text class="lab" x="518" y="152.9">LiDAR returns</text>
<line class="ref dotted" x1="505" x2="505" y1="205.3" y2="219.3"/><text class="lab" x="518" y="217.3">survey plane</text>
</svg>
<!-- /generated:fig3-1-chart -->
<figcaption><b>Figure 3.1.</b> Distances of 7,127 LiDAR returns from a surveyed wall cell, in 1 cm bins, count on a logarithmic axis. The dashed curve is a Gaussian with the same median and robust scale. Code: <code>labs/ch03/robust.py</code>, <code>chart.py</code>.</figcaption>
</figure>

<!-- generated:fig3-1-table -->
| Quantity | Value |
|---|---:|
| returns in the cell | 7,127 |
| survey points in the cell, plane RMS | 197, 1.7 mm |
| median residual | −2.59 cm |
| mean residual | −2.19 cm |
| robust scale, 1.4826 × MAD | 1.76 cm |
| standard deviation | 2.88 cm |
| share beyond 3 robust scales | 5.8 % (Gaussian: 0.27 %) |
| share beyond 5 robust scales | 2.1 % |
| angle between LiDAR and survey normals, TLS | 0.456° |
| the same, Huber | 0.379° |
| bound standard deviation of that angle (Gaussian, per axis) | 0.083°, 0.082° |
<!-- /generated:fig3-1-table -->

Three things in the histogram are not Gaussian noise around the wall. The peak sits 2.6 cm behind the surveyed surface, into the wall, and the returns as a whole do not fit that surface without an offset. 5.8 % of the returns lie beyond three robust scales, where a Gaussian puts 0.27 %. Those tails are uneven, longer on the quadrangle side. The standard deviation (2.89 cm) is 1.6 times the robust scale (1.77 cm), because the tails dominate it.

The normal fitted to these returns is 0.456° from the survey's. The Cramér–Rao bound of Section 3.3, with the robust scale as $\sigma$, puts the standard deviation of each tilt at 0.083°. A difference of more than five standard deviations means the assumptions behind the bound do not hold for this wall. The lab does not isolate which one fails: the returns could come from a range bias, from error in the reference poses, or from points on the stonework that the survey resolved differently. Chapters 6 and 24 take up range error.

## 3.3 Probability for measurement

Two independent Gaussian measurements of the same quantity, $x_1$ with variance $\sigma_1^2$ and $x_2$ with $\sigma_2^2$, combine into one with

$$\hat x = \frac{x_1/\sigma_1^2 + x_2/\sigma_2^2}{1/\sigma_1^2 + 1/\sigma_2^2}, \qquad \frac{1}{\hat\sigma^2} = \frac{1}{\sigma_1^2} + \frac{1}{\sigma_2^2}.$$

Precisions add. This is the product of two Gaussian densities, renormalised, and it is the weighted least squares of Section 3.2 with two rows.

The maximum-likelihood estimate maximises $p(\text{data}\mid\theta)$. The maximum a posteriori estimate maximises $p(\text{data}\mid\theta)\,p(\theta)$. With a Gaussian prior this adds one more weighted row to the least-squares problem, as if the prior were one more measurement. With independent Gaussian noise, maximum likelihood is least squares. With Laplace noise it is least absolute deviations, and Section 3.5 lives between those two.

### Fisher information and the Cramér–Rao bound

For a likelihood $p(\mathbf y\mid\theta)$ the Fisher information is

$$\mathcal I(\theta) = \mathbb E\!\left[-\frac{\partial^2 \log p(\mathbf y\mid\theta)}{\partial\theta\,\partial\theta^\top}\right],$$

and no unbiased estimator has a covariance smaller than $\mathcal I(\theta)^{-1}$. That is the Cramér–Rao bound. It is useful in this course for one reason: it is a known answer for the variance of an estimate, so a simulation can check an estimator against it, and a real-data error far above it says that something besides noise is acting.

For a plane, take $N$ points with true in-plane positions $(u_i, w_i)$ and Gaussian noise $\sigma$ in every axis. To first order only the noise along the normal informs the plane. The tilt about the $w$ axis then behaves like the slope of a line fitted to $(u_i, z_i)$, and

$$\operatorname{var}(\text{tilt}_u) \;\ge\; \frac{\sigma^2}{\sum_i (u_i - \bar u)^2}.$$

On a 2 m square with $N = 1000$, $\sum (u_i-\bar u)^2 \approx N L^2/12 = 333$ m², so the standard deviation is at least $0.02/\sqrt{333} = 1.10$ mrad, 0.0628°. The lab evaluates the bound on the realised positions of each trial and compares it with the variance of total least squares over 4,000 trials:

<!-- generated:crb-table -->
| Patch | N | bound SD of the tilt | variance / bound, both tilts |
|---|---:|---:|---:|
| square, 2 cm noise | 30 | 0.3734° | 1.038, 1.059 |
| square, 2 cm noise | 100 | 0.2003° | 0.980, 1.000 |
| square, 2 cm noise | 1,000 | 0.0628° | 1.058, 0.960 |
| square, 2 cm noise | 10,000 | 0.0198° | 1.005, 0.994 |
| aspect 1, 5 mm noise | 1,000 | 0.0157°, 0.0157° | 1.057, 0.961 |
| aspect 0.1, 5 mm noise | 1,000 | 0.0157°, 0.1571° | 1.017, 0.974 |
| aspect 0.05, 5 mm noise | 1,000 | 0.0157°, 0.3140° | 0.989, 1.036 |
| aspect 0.01, 2 cm noise (breakdown) | 1,000 | 6.2817° | 0.988, 13.798 |
<!-- /generated:crb-table -->

With 4,000 trials a variance has a relative standard error of 2.2 %, and the ratios stay within about two of those of 1 (checks C1 and C2 pass). Narrowing the patch to 10 cm and 5 cm leaves the short-axis tilt where it was and multiplies the long-axis variance by 100 and 400, as $1/\text{aspect}^2$ predicts.

The last row is the case the bound does not cover. A strip 2 cm wide seen with 2 cm noise has its width buried in the noise, and the variance of the long-axis tilt is 13.8 times the bound. The first-order argument above assumed the in-plane positions were known well enough to sort the points along $w$. Errors in the regressor inflate the variance by about $1+\sigma^2/\operatorname{var}(w) = 1 + 0.02^2/(0.02^2/12) = 13$. That row was part of check C2 as first written. It was moved out of C2 before the first run, when this calculation showed the bound could not describe it, and is kept as a reported row.

## 3.4 Nonlinear optimisation

Most estimates in this course minimise a sum of squared residuals $\tfrac12\lVert \mathbf r(x)\rVert^2$ that depends nonlinearly on $x$. Gauss–Newton linearises $\mathbf r$ at the current $x$ with its Jacobian $J$ and solves the linear problem of Section 3.2 for a step:

$$J^\top J\,\Delta x = -J^\top \mathbf r.$$

Near a minimum with small residuals this converges fast. Far from one, nothing in the equations keeps the step short. Levenberg–Marquardt adds a damping term,

$$(J^\top J + \lambda\,\operatorname{diag}(J^\top J))\,\Delta x = -J^\top \mathbf r,$$

and accepts a step only if the cost falls. After a successful step $\lambda$ shrinks (by 3 in the lab's 25-line implementation), after a failed one it grows (by 2). Large $\lambda$ gives a short step along the scaled gradient, small $\lambda$ the Gauss–Newton step. This is a trust region with its radius set implicitly by $\lambda$. A line search keeps the Gauss–Newton direction and chooses only the step length, for example by halving until the cost falls. The lab does not implement line search.

The test problem is the sphere of Chapter 2 seen the way a LiDAR sees one: points on a cap within a half-angle $\alpha$ of the pole, $R = 1$ m, 2 cm noise, residuals $r_i = \lVert \mathbf p_i - \mathbf c\rVert - R$.

**Against MINPACK (check L1, failed).** From the algebraic start, the lab's `lm()` and MINPACK's Levenberg–Marquardt, through `scipy.optimize.least_squares`, were required to agree within $10^{-9}$ m on every one of 1,000 caps. The largest difference was $3.9\times10^{-9}$ m. The cause test on the worst trial showed a well-conditioned problem ($\kappa(J) = 11$) and a stopping problem. `lm()` reaches a point where the cost, a sum of 500 squares, can no longer resolve the decrease still available: rounding the sum costs about $3\times10^{-16}$, the remaining decrease is about $1.5\times10^{-16}$. Every later step is rejected and the cost repeats to the last digit with the gradient at $3.5\times10^{-8}$. MINPACK, with its own acceptance test, gets closer, but restarted 20 times from starts $10^{-6}$ m apart it scatters by $1.7\times10^{-9}$ m. The limit of $10^{-9}$ m was below what either termination reaches. The criterion stays as written, failed. The two implementations agree to 4 nm, five million times smaller than the sensor's noise.

**The algebraic start is biased (check L2, passed).** The algebraic fit of Chapter 2 solves $\lVert\mathbf p\rVert^2 = 2\,\mathbf p\cdot\mathbf c + k$, which is linear. On a 30° cap it returned radii 179.9 mm too small on average (standard error 0.5 mm), while the geometric fit was off by +0.98 ± 0.70 mm. Its residual $\lVert\mathbf p-\mathbf c\rVert^2 - R^2$ is the geometric residual multiplied by $\lVert\mathbf p-\mathbf c\rVert + R$, so it minimises something other than the distances the noise acts on, and on a narrow cap the difference is large. It is a good start for an iterative fit and a poor answer.

**A bad start.** Figure 3.2 starts both methods with the centre 0.8 m beyond the surface on the wrong side, $(0.2, 0.1, 1.8)$ with $R = 1$, so the start sphere curves away from the data.

<figure class="plate">
<!-- generated:fig3-2-chart -->
<svg class="chart" viewBox="0 0 640 300" role="img" aria-labelledby="f32t f32d">
<title id="f32t">Cost per iteration of Gauss-Newton and Levenberg-Marquardt from a bad start</title>
<desc id="f32d">Logarithmic cost axis. Gauss-Newton rises from 2.46 to 4.63 at its first step and jumps to 1.8e+08 at step 5 before settling at 0.4907. Levenberg-Marquardt never rises and settles at 0.4907. Both end at the cost of the best plane, not at the sphere (dotted line, the expected cost at the true sphere).</desc>
<line class="grid" x1="56" x2="490" y1="254.0" y2="254.0"/><text class="tick" x="48" y="258.0" text-anchor="end">10⁻¹</text>
<line class="grid" x1="56" x2="490" y1="207.2" y2="207.2"/><text class="tick" x="48" y="211.2" text-anchor="end">10¹</text>
<line class="grid" x1="56" x2="490" y1="160.4" y2="160.4"/><text class="tick" x="48" y="164.4" text-anchor="end">10³</text>
<line class="grid" x1="56" x2="490" y1="113.6" y2="113.6"/><text class="tick" x="48" y="117.6" text-anchor="end">10⁵</text>
<line class="grid" x1="56" x2="490" y1="66.8" y2="66.8"/><text class="tick" x="48" y="70.8" text-anchor="end">10⁷</text>
<line class="grid" x1="56" x2="490" y1="20.0" y2="20.0"/><text class="tick" x="48" y="24.0" text-anchor="end">10⁹</text>
<text class="tick" x="48" y="14" text-anchor="end">cost</text>
<text class="tick" x="56.0" y="272" text-anchor="middle">0</text>
<text class="tick" x="105.3" y="272" text-anchor="middle">5</text>
<text class="tick" x="154.6" y="272" text-anchor="middle">10</text>
<text class="tick" x="204.0" y="272" text-anchor="middle">15</text>
<text class="tick" x="253.3" y="272" text-anchor="middle">20</text>
<text class="tick" x="302.6" y="272" text-anchor="middle">25</text>
<text class="tick" x="351.9" y="272" text-anchor="middle">30</text>
<text class="tick" x="401.2" y="272" text-anchor="middle">35</text>
<text class="tick" x="450.5" y="272" text-anchor="middle">40</text>
<text class="tick" x="273.0" y="292" text-anchor="middle">iteration (a rejected Levenberg-Marquardt step repeats the cost)</text>
<line class="ref dotted" x1="56" x2="490" y1="254.1" y2="254.1"/>
<polyline class="line s2" points="56.0,221.5 65.9,215.0 75.7,221.3 85.6,222.6 95.5,222.7 105.3,37.3 115.2,201.4 125.0,237.8 134.9,237.8 144.8,237.8 154.6,237.8 164.5,237.8 174.4,237.8 184.2,237.8 194.1,237.8"/>
<circle class="dot s2" cx="56.0" cy="221.5" r="3.5"><title>Gauss-Newton, iteration 0: 2.45918</title></circle>
<circle class="dot s2" cx="65.9" cy="215.0" r="3.5"><title>Gauss-Newton, iteration 1: 4.62528</title></circle>
<circle class="dot s2" cx="75.7" cy="221.3" r="3.5"><title>Gauss-Newton, iteration 2: 2.50731</title></circle>
<circle class="dot s2" cx="85.6" cy="222.6" r="3.5"><title>Gauss-Newton, iteration 3: 2.19162</title></circle>
<circle class="dot s2" cx="95.5" cy="222.7" r="3.5"><title>Gauss-Newton, iteration 4: 2.18355</title></circle>
<circle class="dot s2" cx="105.3" cy="37.3" r="3.5"><title>Gauss-Newton, iteration 5: 1.82559e+08</title></circle>
<circle class="dot s2" cx="115.2" cy="201.4" r="3.5"><title>Gauss-Newton, iteration 6: 17.7794</title></circle>
<circle class="dot s2" cx="125.0" cy="237.8" r="3.5"><title>Gauss-Newton, iteration 7: 0.490708</title></circle>
<circle class="dot s2" cx="134.9" cy="237.8" r="3.5"><title>Gauss-Newton, iteration 8: 0.490689</title></circle>
<circle class="dot s2" cx="144.8" cy="237.8" r="3.5"><title>Gauss-Newton, iteration 9: 0.490689</title></circle>
<circle class="dot s2" cx="154.6" cy="237.8" r="3.5"><title>Gauss-Newton, iteration 10: 0.490689</title></circle>
<circle class="dot s2" cx="164.5" cy="237.8" r="3.5"><title>Gauss-Newton, iteration 11: 0.490689</title></circle>
<circle class="dot s2" cx="174.4" cy="237.8" r="3.5"><title>Gauss-Newton, iteration 12: 0.490689</title></circle>
<circle class="dot s2" cx="184.2" cy="237.8" r="3.5"><title>Gauss-Newton, iteration 13: 0.490689</title></circle>
<circle class="dot s2" cx="194.1" cy="237.8" r="3.5"><title>Gauss-Newton, iteration 14: 0.490689</title></circle>
<polyline class="line s1" points="56.0,221.5 65.9,226.1 75.7,232.2 85.6,234.1 95.5,235.2 105.3,236.0 115.2,236.5 125.0,236.9 134.9,237.2 144.8,237.4 154.6,237.5 164.5,237.6 174.4,237.7 184.2,237.7 194.1,237.8 204.0,237.8 213.8,237.8 223.7,237.8 233.5,237.8 243.4,237.8 253.3,237.8 263.1,237.8 273.0,237.8 282.9,237.8 292.7,237.8 302.6,237.8 312.5,237.8 322.3,237.8 332.2,237.8 342.0,237.8 351.9,237.8 361.8,237.8 371.6,237.8 381.5,237.8 391.4,237.8 401.2,237.8 411.1,237.8 421.0,237.8 430.8,237.8 440.7,237.8 450.5,237.8 460.4,237.8 470.3,237.8 480.1,237.8 490.0,237.8"/>
<circle class="dot s1" cx="56.0" cy="221.5" r="3.5"><title>Levenberg-Marquardt, iteration 0: 2.45918</title></circle>
<circle class="dot s1" cx="65.9" cy="226.1" r="3.5"><title>Levenberg-Marquardt, iteration 1: 1.55171</title></circle>
<circle class="dot s1" cx="75.7" cy="232.2" r="3.5"><title>Levenberg-Marquardt, iteration 2: 0.852878</title></circle>
<circle class="dot s1" cx="85.6" cy="234.1" r="3.5"><title>Levenberg-Marquardt, iteration 3: 0.70852</title></circle>
<circle class="dot s1" cx="95.5" cy="235.2" r="3.5"><title>Levenberg-Marquardt, iteration 4: 0.636348</title></circle>
<circle class="dot s1" cx="105.3" cy="236.0" r="3.5"><title>Levenberg-Marquardt, iteration 5: 0.590044</title></circle>
<circle class="dot s1" cx="115.2" cy="236.5" r="3.5"><title>Levenberg-Marquardt, iteration 6: 0.558872</title></circle>
<circle class="dot s1" cx="125.0" cy="236.9" r="3.5"><title>Levenberg-Marquardt, iteration 7: 0.537626</title></circle>
<circle class="dot s1" cx="134.9" cy="237.2" r="3.5"><title>Levenberg-Marquardt, iteration 8: 0.523066</title></circle>
<circle class="dot s1" cx="144.8" cy="237.4" r="3.5"><title>Levenberg-Marquardt, iteration 9: 0.513056</title></circle>
<circle class="dot s1" cx="154.6" cy="237.5" r="3.5"><title>Levenberg-Marquardt, iteration 10: 0.506156</title></circle>
<circle class="dot s1" cx="164.5" cy="237.6" r="3.5"><title>Levenberg-Marquardt, iteration 11: 0.501393</title></circle>
<circle class="dot s1" cx="174.4" cy="237.7" r="3.5"><title>Levenberg-Marquardt, iteration 12: 0.4981</title></circle>
<circle class="dot s1" cx="184.2" cy="237.7" r="3.5"><title>Levenberg-Marquardt, iteration 13: 0.495821</title></circle>
<circle class="dot s1" cx="194.1" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 14: 0.494244</title></circle>
<circle class="dot s1" cx="204.0" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 15: 0.493151</title></circle>
<circle class="dot s1" cx="213.8" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 16: 0.492394</title></circle>
<circle class="dot s1" cx="223.7" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 17: 0.49187</title></circle>
<circle class="dot s1" cx="233.5" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 18: 0.491506</title></circle>
<circle class="dot s1" cx="243.4" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 19: 0.491254</title></circle>
<circle class="dot s1" cx="253.3" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 20: 0.491079</title></circle>
<circle class="dot s1" cx="263.1" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 21: 0.490958</title></circle>
<circle class="dot s1" cx="273.0" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 22: 0.490874</title></circle>
<circle class="dot s1" cx="282.9" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 23: 0.490815</title></circle>
<circle class="dot s1" cx="292.7" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 24: 0.490775</title></circle>
<circle class="dot s1" cx="302.6" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 25: 0.490748</title></circle>
<circle class="dot s1" cx="312.5" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 26: 0.490729</title></circle>
<circle class="dot s1" cx="322.3" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 27: 0.490716</title></circle>
<circle class="dot s1" cx="332.2" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 28: 0.490716</title></circle>
<circle class="dot s1" cx="342.0" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 29: 0.490716</title></circle>
<circle class="dot s1" cx="351.9" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 30: 0.490707</title></circle>
<circle class="dot s1" cx="361.8" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 31: 0.4907</title></circle>
<circle class="dot s1" cx="371.6" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 32: 0.4907</title></circle>
<circle class="dot s1" cx="381.5" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 33: 0.490699</title></circle>
<circle class="dot s1" cx="391.4" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 34: 0.490699</title></circle>
<circle class="dot s1" cx="401.2" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 35: 0.490698</title></circle>
<circle class="dot s1" cx="411.1" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 36: 0.490697</title></circle>
<circle class="dot s1" cx="421.0" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 37: 0.490697</title></circle>
<circle class="dot s1" cx="430.8" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 38: 0.490697</title></circle>
<circle class="dot s1" cx="440.7" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 39: 0.490697</title></circle>
<circle class="dot s1" cx="450.5" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 40: 0.490697</title></circle>
<circle class="dot s1" cx="460.4" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 41: 0.490697</title></circle>
<circle class="dot s1" cx="470.3" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 42: 0.490697</title></circle>
<circle class="dot s1" cx="480.1" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 43: 0.490697</title></circle>
<circle class="dot s1" cx="490.0" cy="237.8" r="3.5"><title>Levenberg-Marquardt, iteration 44: 0.490697</title></circle>
<line class="line s1" x1="498" x2="512" y1="237.8" y2="237.8"/><text class="lab" x="518" y="241.8">Levenberg-Marquardt</text>
<line class="line s2" x1="498" x2="512" y1="251.8" y2="251.8"/><text class="lab" x="518" y="255.8">Gauss-Newton</text>
<line class="ref dotted" x1="498" x2="512" y1="265.8" y2="265.8"/><text class="lab" x="518" y="269.8">sphere, expected</text>
</svg>
<!-- /generated:fig3-2-chart -->
<figcaption><b>Figure 3.2.</b> Cost per iteration from a start on the wrong side of a 30° cap. Gauss–Newton (orange) first rises, then jumps above 10<sup>8</sup>. Levenberg–Marquardt (blue) never rises; flat stretches are rejected steps. Both stop at 0.4907, the cost of the best plane through the points, not at the sphere (dotted, ½σ<sup>2</sup>(<i>N</i> − 4) = 0.099). Code: <code>labs/ch03/lm.py</code>, <code>chart.py</code>.</figcaption>
</figure>

Levenberg–Marquardt does what it promises: the cost never rises. It does not find the sphere. Both runs end with centres tens or hundreds of kilometres up the axis (Gauss–Newton at 146 km, LM at 52 km) and radii that match the centre's height to within metres, a sphere so large it is a plane. The final costs, 0.49069 and 0.49070, sit within $10^{-5}$ of the plane fitted by total least squares to the same points (0.49068). Both stop when $J^\top J$ becomes singular, with the null direction of Section 3.1. From the algebraic start the same `lm()` reaches a cost of 0.1085, just below the 0.1091 of the true sphere on the same points.

The start had the curvature's sign wrong, and between a sphere curving one way and a sphere curving the other lies the plane, where $R$ is infinite. Damping makes each step safe. It does not make a global minimum reachable. A parameterisation by curvature $1/R$ would put the plane at a finite point. The lab does not test whether that lets the fit cross it.

### Sparsity

In a pose graph each pose is a node and each relative measurement an edge. The matrix $H = J^\top J$ has a block at $(i, j)$ only where an edge joins poses $i$ and $j$. Solvers factor $H = LL^\top$ by Cholesky, and $L$ can have entries where $H$ has none. That is fill-in, and the order of the poses decides how much of it there is.

The lab builds the graph from the reference trajectory of Keble College 04 at one pose per second: 681 nodes, 680 odometry edges, and 167 loop closures, one for each pose within 2 m of an earlier pose at least 60 s older. It factors the pattern as a scalar matrix: the graph Laplacian plus the identity, so one entry stands for one 6 × 6 block of a real pose graph.

<figure class="plate">
<img src="../assets/ch03/graph.webp" alt="Four square sparsity plots of 681 by 681 matrices. The first, H in time order, is a thin diagonal with short diagonal streaks off it where loops close. The second, its Cholesky factor in time order, has large filled triangles below the diagonal. The third, the factor in a random order, is a scatter of points densest in the bottom-right corner. The fourth, the factor in reverse Cuthill–McKee order, is a thin band along the diagonal." loading="lazy">
<figcaption><b>Figure 3.3.</b> Nonzero pattern of <i>H</i> and of its Cholesky factor <i>L</i> for the Keble College 04 pose graph. Time order fills 32,591 entries, a random order 3,885, reverse Cuthill–McKee 3,167. <i>H</i> itself has 2,375 of 463,761. Code: <code>labs/ch03/graph.py</code>.</figcaption>
</figure>

Time order, the order in which poses arrive, is the worst of the three. When a loop closes between pose $i$ and pose $j$, eliminating $i$ connects its neighbours to $j$, and the connection is carried down the chain to $j$. Every pose between them gains an entry. The filled triangles in Figure 3.3 are those bands. A random order breaks the chain into short pieces before the long edges are reached, and reverse Cuthill–McKee goes further by numbering the graph breadth-first, keeping every edge near the diagonal.

Three checks fix the bookkeeping. $H$ has $n$ + 2 × (number of edges) = 2,375 nonzeros (G1). Without loop closures, time order gives a tridiagonal factor with exactly $2n - 1 = 1361$ entries (G2). SuperLU, a separate factorisation with the order fixed and pivoting off, counts the same entries as the lab in all three orders (G3).

G3 failed on the first run. The lab counted entries with $|L_{ij}| > 10^{-12}$ and found 7,879 in time order, where SuperLU found 32,591. Neither the code nor SuperLU was wrong about the factor. Fill-in is structural, and the fill entries far from the diagonal are tiny but not zero. An exact count of $L_{ij} \ne 0$ and a symbolic elimination of the graph both gave SuperLU's numbers, and the lab now counts exactly. The tiny entries are still reported, because they show something useful: in time order 24,712 of the factor's 32,591 entries are below $10^{-12}$. The values carried along the chain from a loop closure shrink fast, even though the pattern says they are there.

## 3.5 Robust estimation

The tails of Figure 3.1 come from real returns, and a least-squares fit gives each of them a pull proportional to its residual. An M-estimator replaces the square by a loss $\rho$ that grows more slowly. The Huber loss is quadratic up to $k s$ and linear beyond it,

$$\rho(r) = \begin{cases} \tfrac12 r^2 & |r| \le ks \\ ks\,|r| - \tfrac12 (ks)^2 & |r| > ks\end{cases},$$

with a scale $s$ and $k = 1.345$, the value at which the estimate keeps 95 % of the least-squares efficiency when the noise is Gaussian. The derivative $\psi = \rho'$ is the influence of one residual on the estimate. For Huber it is capped at $ks$.

Iteratively reweighted least squares solves the Huber problem by alternation. Weight each point by $w_i = \min(1, ks/|r_i|)$, solve the weighted total least squares of Section 3.2, recompute the residuals, repeat. The loss is convex in the residuals, so this and a direct minimisation of the Huber objective should reach the same plane. Check R1 required it within $10^{-6}$ rad and $10^{-6}$ m. The direct minimiser is BFGS with the analytic gradient over two angles of the normal and the offset.

| Data | IRLS iterations | BFGS iterations | angle between the two normals |
|---|---:|---:|---:|
| 1,000 points, 10 % outliers | 17 | 8 | $1.5\times10^{-8}$ rad |
| 1,000 points, 50 % outliers | 212 | 16 | 0 |
| wall cell of Figure 3.1, $s$ = robust scale | 15 | 10 | $1.5\times10^{-8}$ rad |

R1 passes on all three. It did not on the first smoke run. With finite-difference gradients BFGS stopped on "precision loss" 6.6 μrad from the IRLS answer, and a Nelder–Mead restart from that point reached the IRLS normal with a lower objective. The analytic gradient fixed it. IRLS costs more iterations as the share of down-weighted points grows. Each iteration is one weighted plane fit, linear in the number of points, so the count matters less than it looks.

**What Huber does not remove (check R2, failed).** The synthetic set has 1,000 points with 2 cm noise on $z = 0$, and 10 % of them replaced by outliers 0.1 to 1 m in front of the plane, all on one side. The criterion, written before the run, wanted the Huber offset within three standard deviations of the bound $\sigma/\sqrt{N_\text{in}} = 0.67$ mm. It came out at 3.44 mm, 5.1 standard deviations. Total least squares was at 54.6 mm.

The criterion was wrong, not the code. Huber caps each outlier's influence at $ks$, but a hundred capped pulls in the same direction still move the estimate. The influence function predicts the shift: with $m$ outliers among $n_\text{in}$ inliers,

$$\delta \approx \frac{m}{n_\text{in}} \cdot \frac{ks}{2\Phi(k)-1} = \frac{100}{900}\cdot\frac{1.345 \times 0.02}{0.8213} = 3.64 \text{ mm},$$

where $2\Phi(k)-1$ is the share of inliers inside the quadratic zone. The measured 3.44 mm is within 6 % of it. R2 stays in the record as failed.

A loss whose influence falls back to zero removes the bias. The SLAM Handbook lists such redescending losses next to Huber, Tukey's biweight among them, and warns that they are not convex, so the solver needs a start near the answer (Carlone et al., 2026, Sec. 3.3). `labs/ch03/fix_robust.py` runs the biweight on the R2 set itself, starting from the Huber plane, with $c = 4.685$, the constant that keeps 95 % efficiency under Gaussian noise. Its cut-off, $cs$ = 9.4 cm, lies below the nearest outlier. All 100 outliers end with zero weight, and the offset is −0.16 mm, a quarter of a bound standard deviation. A fit to the 900 points known to be inliers gives −0.08 mm. Both checks written before that run passed. R2 itself stays failed, because it is a statement about Huber.

**Half the points wrong (check R3, passed).** With 50 % one-sided outliers the Huber offset was 116 mm, total least squares 287 mm. The docstring's prediction that the Huber bias would level off near $ks = 2.7$ cm was also wrong. The estimate sits where the capped pulls from both sides balance, and with equal numbers on each side that point lies inside the band of outliers. Check R3 asked only for more than ten bound standard deviations of error, and that held.

RANSAC takes a different route. Draw three points, fit the plane through them, count the points within a threshold (5 cm here), keep the best plane, then refit by total least squares on its inliers. If a fraction $w$ of the points are inliers, $N$ draws contain at least one all-inlier sample with probability $p$ when

$$N = \frac{\log(1-p)}{\log(1-w^3)}.$$

The lab updates $N$ from the best inlier fraction found so far, with $p = 0.999$. At 50 % outliers the best sample had 491 inliers out of 1,000, so $N = \log(0.001)/\log(1-0.491^3) = 54.8$, and the run took 55 draws. At 10 % outliers it took 7 ($w = 0.858$, $N = 6.9$). The offset after the refit was 1.46 mm in both cases, within the 3-standard-deviation criterion. RANSAC pays for this with an assumption: a threshold that separates inliers from outliers. With the 2 cm noise of the synthetic set a 5 cm threshold is 2.5 σ and keeps about 99 % of the inliers. On real data the threshold has to come from a measured noise level, which is one reason Chapter 6 measures it.

On the wall, Huber turned the normal from 0.456° to 0.379° away from the survey, still more than four bound standard deviations. The median offset of 2.6 cm is a shift of the bulk of the returns, not a few far ones, and no loss that only down-weights large residuals removes a shift of the bulk.

## 3.6 Floating-point arithmetic at map scale

A 32-bit float has a 24-bit significand. Near a value $x$ the spacing between neighbouring floats is $\operatorname{ulp}(x) = 2^{\lfloor \log_2 |x|\rfloor - 23}$:

| $\lvert x\rvert$ | 1 m | 10 m | 100 m | 200 m | 1 km | 10 km | 100 km | 1,000 km |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| spacing | 0.12 μm | 0.95 μm | 7.6 μm | 15 μm | 61 μm | 0.98 mm | 7.8 mm | 6.25 cm |

At the 100 to 200 m of the course's site frame that is fine for storing a coordinate. The trouble starts when a computation squares a coordinate. Brute-force nearest-neighbour code on a GPU often writes the squared distance as

$$\lVert \mathbf x - \mathbf y\rVert^2 = \lVert\mathbf x\rVert^2 + \lVert\mathbf y\rVert^2 - 2\,\mathbf x\cdot\mathbf y,$$

because the last term over all pairs is one matrix product. PyTorch's `cdist` does this by default once either set holds more than 25 points. At $\lVert\mathbf x\rVert = 120$ m each squared norm is about 14,400 m² with a spacing of $2^{-10}$ m², and the three terms cancel to a few square centimetres. The error in the distance $d$ is about $\operatorname{ulp}(\lVert\mathbf x\rVert^2)/(2d)$, roughly 1 cm for $d = 5$ cm.

The lab measures this on real points: 185,270 fused returns within 4 m of the doorway of Figure 1.2 and their nearest survey points, at a median distance of 4.96 cm. Each distance is computed once in double precision and twice in single precision, by direct difference and by the expanded form, in the site frame and after moving the cloud to a local origin and to 1, 10 and 100 km.

<figure class="plate">
<!-- generated:fig3-4-chart -->
<svg class="chart" viewBox="0 0 640 320" role="img" aria-labelledby="f34t f34d">
<title id="f34t">Error of a float32 point-to-point distance against the distance of the points from the origin</title>
<desc id="f34d">Logarithmic error axis. The direct difference in float32 stays below a micrometre near the origin and grows to 1.8 mm at 100 km. The expanded form has a median error of 1.1 cm already at the site's own coordinates, about the size of the distances being measured (dashed line), and a 99th percentile of 45 m at 100 km. Values in the table below.</desc>
<line class="grid" x1="64" x2="470" y1="251.0" y2="251.0"/><text class="tick" x="56" y="255.0" text-anchor="end">10⁻⁶</text>
<line class="grid" x1="64" x2="470" y1="209.0" y2="209.0"/><text class="tick" x="56" y="213.0" text-anchor="end">10⁻⁴</text>
<line class="grid" x1="64" x2="470" y1="167.0" y2="167.0"/><text class="tick" x="56" y="171.0" text-anchor="end">10⁻²</text>
<line class="grid" x1="64" x2="470" y1="125.0" y2="125.0"/><text class="tick" x="56" y="129.0" text-anchor="end">10⁰</text>
<line class="grid" x1="64" x2="470" y1="83.0" y2="83.0"/><text class="tick" x="56" y="87.0" text-anchor="end">10²</text>
<line class="grid" x1="64" x2="470" y1="41.0" y2="41.0"/><text class="tick" x="56" y="45.0" text-anchor="end">10⁴</text>
<text class="tick" x="56" y="14" text-anchor="end">mm</text>
<text class="tick" x="104.6" y="290" text-anchor="middle">local origin</text>
<text class="tick" x="185.8" y="290" text-anchor="middle">site frame</text>
<text class="tick" x="185.8" y="303" text-anchor="middle">|x| ≈ 120 m</text>
<text class="tick" x="267.0" y="290" text-anchor="middle">1 km</text>
<text class="tick" x="348.2" y="290" text-anchor="middle">10 km</text>
<text class="tick" x="429.4" y="290" text-anchor="middle">100 km</text>
<line class="ref" x1="64" x2="470" y1="89.4" y2="89.4"/>
<polyline class="line s2" points="104.6,134.7 185.8,89.7 267.0,71.4 348.2,49.4 429.4,27.2"/>
<circle class="dot s2" cx="104.6" cy="134.7" r="4.5"><title>local origin, expanded, 99th pct: 0.345 mm</title></circle>
<circle class="dot s2" cx="185.8" cy="89.7" r="4.5"><title>site frame, |x| ≈ 120 m, expanded, 99th pct: 48.2 mm</title></circle>
<circle class="dot s2" cx="267.0" cy="71.4" r="4.5"><title>1 km, expanded, 99th pct: 357 mm</title></circle>
<circle class="dot s2" cx="348.2" cy="49.4" r="4.5"><title>10 km, expanded, 99th pct: 3.99e+03 mm</title></circle>
<circle class="dot s2" cx="429.4" cy="27.2" r="4.5"><title>100 km, expanded, 99th pct: 4.52e+04 mm</title></circle>
<polyline class="line s3" points="104.6,163.9 185.8,103.4 267.0,87.7 348.2,87.2 429.4,88.2"/>
<circle class="dot s3" cx="104.6" cy="163.9" r="4.5"><title>local origin, expanded, median: 0.0141 mm</title></circle>
<circle class="dot s3" cx="185.8" cy="103.4" r="4.5"><title>site frame, |x| ≈ 120 m, expanded, median: 10.7 mm</title></circle>
<circle class="dot s3" cx="267.0" cy="87.7" r="4.5"><title>1 km, expanded, median: 60.1 mm</title></circle>
<circle class="dot s3" cx="348.2" cy="87.2" r="4.5"><title>10 km, expanded, median: 63.4 mm</title></circle>
<circle class="dot s3" cx="429.4" cy="88.2" r="4.5"><title>100 km, expanded, median: 56.6 mm</title></circle>
<polyline class="line s1" points="104.6,250.2 185.8,251.0 267.0,163.7 348.2,144.7 429.4,119.5"/>
<circle class="dot s1" cx="104.6" cy="250.2" r="4.5"><title>local origin, direct, median: 1.09e-06 mm</title></circle>
<circle class="dot s1" cx="185.8" cy="251.0" r="4.5"><title>site frame, |x| ≈ 120 m, direct, median: 9.96e-07 mm</title></circle>
<circle class="dot s1" cx="267.0" cy="163.7" r="4.5"><title>1 km, direct, median: 0.0144 mm</title></circle>
<circle class="dot s1" cx="348.2" cy="144.7" r="4.5"><title>10 km, direct, median: 0.115 mm</title></circle>
<circle class="dot s1" cx="429.4" cy="119.5" r="4.5"><title>100 km, direct, median: 1.83 mm</title></circle>
<line class="line s2" x1="478" x2="492" y1="27.2" y2="27.2"/><text class="lab" x="498" y="31.2">expanded, 99th pct</text>
<line class="line s3" x1="478" x2="492" y1="88.2" y2="88.2"/><text class="lab" x="498" y="92.2">expanded, median</text>
<line class="ref" x1="478" x2="492" y1="102.2" y2="102.2"/><text class="lab" x="498" y="106.2">median distance</text>
<line class="line s1" x1="478" x2="492" y1="119.5" y2="119.5"/><text class="lab" x="498" y="123.5">direct, median</text>
</svg>
<!-- /generated:fig3-4-chart -->
<figcaption><b>Figure 3.4.</b> Error of a single-precision distance against the distance of the points from the origin, logarithmic error axis. The dashed line is the median distance being measured. Code: <code>labs/ch03/fp32.py</code>, <code>chart.py</code>.</figcaption>
</figure>

<!-- generated:fig3-4-table -->
| Origin | direct, median (mm) | direct, max (mm) | expanded, median (mm) | expanded, 99th pct (mm) | expanded, computed as 0 |
|---|---:|---:|---:|---:|---:|
| local origin | 1.09e-06 | 0.000176 | 0.0141 | 0.345 | 0 % |
| site frame, |x| ≈ 120 m | 9.96e-07 | 0.000176 | 10.7 | 48.2 | 27 % |
| 1 km | 0.0144 | 0.0754 | 60.1 | 357 | 71 % |
| 10 km | 0.115 | 0.652 | 63.4 | 3.99e+03 | 82 % |
| 100 km | 1.83 | 10.5 | 56.6 | 4.52e+04 | 89 % |
<!-- /generated:fig3-4-table -->

In the site frame the expanded form has a median error of 1.07 cm against a predicted 0.98 cm (check F2), and 27 % of the distances come out as exactly zero because the sum cancelled to nothing or below it. With the origin moved into the cloud, the same code is off by 0.014 mm (F3). From 1 km on, most distances are computed as zero, so the median error is simply the median distance, and the 99th percentile shows what the rest look like: 0.36 m at 1 km, 4 m at 10 km, 45 m at 100 km.

The direct difference stays within its rounding bound everywhere (F1). In the site frame and at the local origin it is wrong by about a nanometre, which needs a word of explanation. The stored coordinates are already single-precision numbers, so nothing is rounded on loading, and subtracting two floats within a factor of two of each other is exact (Sterbenz's lemma). Only the squares and the square root round. The shifted clouds were moved in double precision and then rounded to single, and there the error follows the spacing table: 0.014 mm at 1 km, 1.8 mm at 100 km.

The course therefore keeps coordinates in the site frame, close enough to the origin that single precision stores them to micrometres, subtracts before squaring, and centres a point set before handing it to any routine that might expand the square. Georeferenced coordinates, with values of $10^5$ to $10^6$ m, are converted to the site frame on reading and never stored as float.

## Run it yourself

The labs read Chapter 1's run directory (`runs/ch01`, with `fig/` inside) and, for the pose graph, the reference trajectory of the dataset. Each takes under a minute on one CPU.

```bash
python -W error -m labs.ch03.crb runs/ch03/crb --smoke
python -W error -m labs.ch03.crb runs/ch03/crb
python -W error -m labs.ch03.robust runs/ch01/fig runs/ch01 runs/ch03/robust --smoke
python -W error -m labs.ch03.robust runs/ch01/fig runs/ch01 runs/ch03/robust
python -W error -m labs.ch03.lm runs/ch03/lm --smoke
python -W error -m labs.ch03.lm runs/ch03/lm
python -W error -m labs.ch03.fix_robust runs/ch03/fix_robust
python -W error -m labs.ch03.fp32 runs/ch01 runs/ch03/fp32 --smoke
python -W error -m labs.ch03.fp32 runs/ch01 runs/ch03/fp32
SPIRES_ROOT=<dataset root> python -W error -m labs.ch03.graph runs/ch03/graph
python labs/ch03/chart.py runs/ch03
```

The four labs with a smoke mode write `smoke/` or `full/` under the directory they are given. Every lab states its checks in its docstring, written before the first run, together with the history of any check that was revised or failed. `crb`, `fp32` and `graph` end with `"PASS": true`. `robust` and `lm` end with `"PASS": false`, the R2 and L1 failures above. Published outputs are in `results/ch03/`. Values to compare:

| File and key | Value |
|---|---|
| `crb/full/crb.json`, `C3.ols_bias_in_se` | 118.6 |
| `robust/full/robust.json`, `R2.huber_offset_m` | 0.003441 |
| `lm/full/lm.json`, `L2.alg_bias_m` | −0.17987 |
| `fp32/full/fp32.json`, `site.f32_expand.median_m` | 0.010672 |
| `graph/graph.json`, `nnz_L` | time 32,591, random 3,885, rcm 3,167 |
| `fix_robust/fix_robust.json`, `biweight_offset_m` | -0.000157 |

## Exercises

1. **Plane against the bound.** Fit a plane by total least squares to 300 points on a 1 m square with 1 cm noise, many times, and compare the variance of the tilt with the bound. What should the bound's standard deviation be?
   *Answer: $\sum (u_i - \bar u)^2 \approx 300/12 = 25$ m², so $0.01/5 = 2$ mrad, 0.115°. The ratio of variance to bound should be near 1, within about $\sqrt{2/M}$ for $M$ trials*
2. **Huber two ways.** Change $k$ in `robust.py` to 0.5 and to 3.0. Should R1 still pass?
   *Answer: yes. For any $k > 0$ the Huber loss is convex in the residuals, so IRLS and direct minimisation share one minimum. Smaller $k$ down-weights more points and IRLS needs more iterations*
3. **Attenuation by hand.** Repeat the calculation of Section 3.2 for a plane tilted by 30°, everything else as in check C3. Is ordinary least squares better or worse there?
   *Answer: $\operatorname{var}(x) = (\cos 30°)^2/3 = 0.25$ m², $\lambda = 0.99840$, slope 0.577 drops by 0.000923, angle error $-0.000923/(1+1/3) = -0.69$ mrad. A third of the error at 60°: the steeper the plane, the more the regressor's noise matters*
4. **When a matrix is singular.** At the end of the Levenberg–Marquardt run in Figure 3.2, $\kappa(J) = 1.5\times10^{11}$. What is $\kappa(J^\top J)$, and why does solving the normal equations fail where a QR solve on $J$ might not?
   *Answer: $2.2\times10^{22}$, five million times $1/\epsilon$. QR works with $\kappa(J)$ itself, which is still 30,000 times below $1/\epsilon$*
5. **RANSAC budget.** How many three-point draws does RANSAC need for 99.9 % confidence at 70 % outliers? And for a line fitted from two points?
   *Answer: $\log(0.001)/\log(1 - 0.3^3) = 252.4$, so 253 draws for a plane; $\log(0.001)/\log(1-0.3^2) = 73.2$, so 74 for a line*
6. **Earth-centred coordinates.** A map stored in an Earth-centred frame has coordinates near 6,400 km. What is the float32 spacing there, and what would the expanded distance formula return for points 5 cm apart?
   *Answer: $2^{22-23} = 0.5$ m. The squared norms are near $4\times10^{13}$ m² with a spacing of $2^{45-23} = 4.2\times10^6$ m², so the expanded form returns zero or a number of order kilometres*
7. **Fill-in by hand.** A chain of $n$ poses has one extra edge, between the first and the last. How many nonzeros does the Cholesky factor have in time order? Check your answer with the elimination game on $n = 4$.
   *Answer: $3n - 3$. Eliminating pose $i$ connects pose $i+1$ to pose $n$, so poses 1 to $n-2$ each hold an entry in column $n$, the first from the edge itself and the rest as fill. Add $n$ diagonal and $n-1$ chain entries. For $n = 4$: four diagonal entries, three chain entries, $(1, 4)$ and $(2, 4)$, nine in all*
8. **Why a nanometre.** In Figure 3.4 the direct difference in the site frame is wrong by about $10^{-9}$ m, far below the spacing of 7.6 μm at 100 m. Show which operations round and which do not.
   *Answer: the coordinates are stored as float32 already, so loading does not round. Two floats within a factor of two subtract exactly. The squares, the sum and the square root each round once relative to a distance of a few centimetres, at a spacing of about $10^{-9}$ m*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Golub, G. H. and Van Loan, C. F. (2013). *Matrix Computations*, 4th edition. Johns Hopkins University Press. SVD, QR, conditioning. [P]
- Van Huffel, S. and Vandewalle, J. (1991). *The Total Least Squares Problem: Computational Aspects and Analysis*. SIAM. [I]
- Kay, S. M. (1993). *Fundamentals of Statistical Signal Processing, Volume I: Estimation Theory*. Prentice Hall. Fisher information and the Cramér–Rao bound. [I]
- Levenberg, K. (1944). A method for the solution of certain non-linear problems in least squares. *Quarterly of Applied Mathematics* 2(2), 164–168. [I]
- Marquardt, D. W. (1963). An algorithm for least-squares estimation of nonlinear parameters. *Journal of the Society for Industrial and Applied Mathematics* 11(2), 431–441. [I]
- Moré, J. J. (1978). The Levenberg–Marquardt algorithm: implementation and theory. In *Numerical Analysis*, Lecture Notes in Mathematics 630, 105–116. Springer. The algorithm behind MINPACK. [R]
- Kåsa, I. (1976). A circle fitting procedure and its error analysis. *IEEE Transactions on Instrumentation and Measurement* 25(1), 8–14. The algebraic fit. [I]
- Huber, P. J. (1964). Robust estimation of a location parameter. *Annals of Mathematical Statistics* 35(1), 73–101. [I]
- Carlone, L., Kim, A., Barfoot, T., Cremers, D. and Dellaert, F. (eds.) (2026). *SLAM Handbook: From Localization and Mapping to Spatial Intelligence*, chapter 3. Cambridge University Press. Robust losses, Tukey's biweight among them, and their solvers. [P]
- Hampel, F. R. (1974). The influence curve and its role in robust estimation. *Journal of the American Statistical Association* 69(346), 383–393. The influence function behind the R2 prediction. [P]
- Fischler, M. A. and Bolles, R. C. (1981). Random sample consensus: a paradigm for model fitting with applications to image analysis and automated cartography. *Communications of the ACM* 24(6), 381–395. [I]
- Cuthill, E. and McKee, J. (1969). Reducing the bandwidth of sparse symmetric matrices. *Proceedings of the 24th ACM National Conference*, 157–172. Used through SciPy. [P]
- Dellaert, F. and Kaess, M. (2017). Factor graphs for robot perception. *Foundations and Trends in Robotics* 6(1–2), 1–139. Sparsity and ordering in pose graphs. [P]
- Goldberg, D. (1991). What every computer scientist should know about floating-point arithmetic. *ACM Computing Surveys* 23(1), 5–48. [P]
- Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms*, 2nd edition. SIAM. Rounding error analysis, Sterbenz's lemma. [P]

## State of this chapter

| Item | Status |
|---|---|
| 3.1 linear algebra | written |
| 3.2 least squares, wall residuals | written, check C3 passes and matches the attenuation formula within 1.5 standard errors |
| 3.3 probability, Cramér–Rao bound | written, checks C1 and C2 pass; C2 revised before its first run |
| 3.4 Gauss–Newton and Levenberg–Marquardt | written, L2 passes, **L1 fails** (4 nm against 1 nm), cause measured; line search described, not implemented |
| 3.4 sparsity | written, G1–G3 pass after the nonzero count was corrected |
| 3.5 robust estimation | written, R1 and R3 pass, **R2 fails**, cause predicted within 6 %. Tukey's biweight from the Huber start (`fix_robust.py`) passes both checks written for it |
| 3.6 floating point | written, F1–F3 pass |
| Exercises | answers checked by hand; exercise 7 also by a test |
| Re-run from a clean clone of commit `31cfb1c` | all nine result files byte-identical to the runs the text quotes; 23 tests pass |
| `fix_robust.py` re-run from a clean clone of commit `1afab55` | output matches the numbers above; 66 tests pass |
