# 21. Mathematical foundations: from EM to variational EM

Part F fits a model in which every reported event of the sensor has a hidden cause: a mapped surface, an unmapped foreground object or clutter. The parameters are found by expectation–maximisation. This chapter derives EM and the variants Part F will use, states what each guarantees and what it does not, and runs all of them on a one-dimensional problem taken from the walk: the signed distances that the returns give one 5 cm voxel.

That problem is the setting of Chapters 18 to 20. Chapter 18's fusion stores the mean of these distances, and Section 21.7 shows that the mean is the maximum-likelihood estimate under Gaussian range noise. Chapter 20 found that on real data the mean stops improving with more sweeps. A mixture that gives some distances to a second cause is the simplest model that could change that, and this chapter measures whether it does.

## 21.1 Latent-variable models

A latent-variable model has observations $x_1, \dots, x_n$, a hidden variable $z_i$ for each, and parameters $\theta$. The complete-data likelihood $p(x, z \mid \theta)$ is the probability of the observations together with their hidden causes. It is usually simple: if each cause were known, each component could be fitted on its own data. The observed-data likelihood sums the hidden variables out,

$$
\log p(x \mid \theta) = \sum_i \log \sum_{z_i} p(x_i, z_i \mid \theta).
$$

The logarithm of a sum couples the components, so the maximum has no closed form even when each component's has one.

The voxel model of this chapter has one surface position $\mu_v$ per voxel $v$ and, for each distance $d_i$ of voxel $v(i)$, a hidden label: surface or not. With probability $\pi$ the distance comes from the surface, $d_i \sim \mathcal N(\mu_{v(i)}, \sigma^2)$, and otherwise it is spread evenly over the truncation band, $d_i \sim \mathcal U(-T, T)$ with $T$ = 15 cm:

$$
p(d_i \mid \theta) = \pi\, \mathcal N(d_i; \mu_{v(i)}, \sigma^2) + \frac{1 - \pi}{2T}.
$$

## 21.2 EM from a lower bound

For any distribution $q(z)$ over the hidden variables,

$$
\log p(x \mid \theta) = \underbrace{\mathbb E_q\!\left[\log \frac{p(x, z \mid \theta)}{q(z)}\right]}_{\mathcal L(q, \theta)} + \mathrm{KL}\big(q(z) \,\|\, p(z \mid x, \theta)\big).
$$

Both sides are exact: expanding $p(x, z \mid \theta) = p(z \mid x, \theta)\, p(x \mid \theta)$ inside $\mathcal L$ gives $\log p(x \mid \theta)$ minus the KL term. The KL divergence is never negative, so $\mathcal L$ is a lower bound on the log-likelihood, equal to it when $q$ is the exact posterior.

EM alternates two maximisations of the same bound:

- E-step: with $\theta$ fixed, set $q(z) = p(z \mid x, \theta^{(t)})$. The KL term becomes zero and the bound touches the log-likelihood
- M-step: with $q$ fixed, set $\theta^{(t+1)} = \arg\max_\theta \mathcal L(q, \theta)$, which is the maximum of the expected complete-data log-likelihood $Q(\theta \mid \theta^{(t)}) = \mathbb E_q[\log p(x, z \mid \theta)]$

For the voxel model the E-step gives each distance a responsibility, the posterior probability that it came from the surface,

$$
r_i = \frac{\pi\, \mathcal N(d_i; \mu_{v(i)}, \sigma^2)}{\pi\, \mathcal N(d_i; \mu_{v(i)}, \sigma^2) + (1 - \pi)/2T},
$$

and the M-step is a set of weighted averages:

$$
\mu_v = \frac{\sum_{i \in v} r_i d_i}{\sum_{i \in v} r_i}, \qquad \pi = \frac{1}{n}\sum_i r_i, \qquad \sigma^2 = \frac{\sum_i r_i (d_i - \mu_{v(i)})^2}{\sum_i r_i}.
$$

## 21.3 What monotone ascent guarantees, and what it does not

Each step cannot lower the log-likelihood. After the E-step $\log p(x \mid \theta^{(t)}) = \mathcal L(q^{(t)}, \theta^{(t)})$. The M-step can only raise $\mathcal L$, and $\mathcal L$ never exceeds the log-likelihood, so

$$
\log p(x \mid \theta^{(t+1)}) \ge \mathcal L(q^{(t)}, \theta^{(t+1)}) \ge \mathcal L(q^{(t)}, \theta^{(t)}) = \log p(x \mid \theta^{(t)}).
$$

That is all it guarantees. The sequence of log-likelihoods converges if it is bounded above. The parameters converge, under regularity conditions (Wu, 1983), to a stationary point. That point can be a local maximum or a saddle point, and which one depends on where EM started. Near the solution EM converges linearly, at a rate set by the fraction of the information that the hidden variables hold (Dempster, Laird and Rubin, 1977). When the components overlap, that fraction is close to one and EM is slow.

The guarantee also needs the log-likelihood to have a maximum, and the voxel model with $\sigma$ estimated has none. A voxel can place $\mu_v$ exactly on one of its distances and give the rest to the uniform part. As $\sigma \to 0$ that one term grows without bound while the others stay finite. EM follows the ascent faithfully into this degenerate solution. The lab's first smoke run did exactly that, and the lab's history records it. The models below fix $\sigma$ at the 2 cm precision the QT64 manual states, or put a prior on it.

Which stationary point EM reaches can depend on differences far below anything measured. The lab fitted the Gaussian-plus-uniform model to the largest smoke square twice, 717,375 voxels and 9.2 million distances. The second fit started from the voxel means plus Gaussian noise of $10^{-12}$ m. After 300 iterations, 13,681 voxels (1.9 %) differed by more than 1 mm, some by 30 cm, and the shared $\pi$ moved from 0.7303 to 0.7313. Two causes, each found by its own test (`labs/ch21/diag_split.py`), account for those voxels:

- 81 % of them start at a minimum of their own log-likelihood in $\mu_v$, against 15 % of all voxels. A voxel with two distances more than $2\sigma$ apart starts at their mean, which is the low point between two peaks, and a perturbation decides which peak it climbs
- almost all of the rest (99.7 %, against 26 % of voxels that did not move) have two or more maxima. They change maximum when the shared $\pi$ moves, because the voxels of the first group moved it

The first hypothesis was written with a threshold of 90 % and reached 81 %, so it is recorded as failed even though it explains most of the effect. The median voxel that moved has two distances, against five for all voxels. The same sensitivity explains what the lab found when its E-step was rewritten to run in parallel. The two versions add the same numbers in a different order. On the smoke run they agree to $10^{-16}$ for the plain mean and variational EM, but the mixture's $\pi$ differs in the fifth digit and one square has 62 more triangles.

## 21.4 Generalised EM and conditional maximisation

Ascent does not need the M-step to reach the maximum. Any $\theta^{(t+1)}$ with $Q(\theta^{(t+1)} \mid \theta^{(t)}) \ge Q(\theta^{(t)} \mid \theta^{(t)})$ keeps the inequality chain of Section 21.3; this is generalised EM. Expectation–conditional maximisation (ECM; Meng and Rubin, 1993) uses this freedom. It splits $\theta$ into blocks and maximises $Q$ over each block in turn with the others fixed, which helps when each block has a closed form and the joint maximum does not. ECME (Liu and Rubin, 1994) maximises some blocks over the observed log-likelihood itself instead of $Q$, which can converge faster and keeps the ascent.

The lab's second model is a Student $t$ for the distances of each voxel, with a heavy tail in place of the uniform part:

$$
p(d_i \mid \theta) = t_\nu(d_i; \mu_{v(i)}, \sigma^2).
$$

Written as a Gaussian whose precision is scaled by a hidden $u_i \sim \mathrm{Gamma}(\nu/2, \nu/2)$, its E-step gives each distance a weight

$$
w_i = \mathbb E[u_i \mid d_i] = \frac{\nu + 1}{\nu + (d_i - \mu_{v(i)})^2 / \sigma^2}.
$$

The first block is then a weighted mean, $\mu_v = \sum w_i d_i / \sum w_i$. The second, the degrees of freedom $\nu$, has no closed form. The lab takes one Newton step in $\log \nu$ on the observed log-likelihood.

A Newton step is not guaranteed to go uphill: far from the maximum the quadratic model can be wrong. Without a check, one step can lower the log-likelihood, and the inequality chain breaks. The step check evaluates the log-likelihood at the proposed value and halves the step until it does not fall. That restores the guarantee, at the cost of one more pass over the data per halving. The weights $w_i$ are also where a robust loss comes from: they are the weights of iteratively reweighted least squares for the $t$ loss, $\frac{\nu+1}{2}\log(1 + r^2/\nu\sigma^2)$. That correspondence holds for this model because it was derived here. The chapter claims no wider one.

## 21.5 Mean-field variational EM

If the posterior over the hidden variables cannot be computed, the E-step cannot set $q$ to it. Variational EM keeps the bound of Section 21.2 but restricts $q$ to a family that can be handled, and maximises $\mathcal L$ over that family. The bound is then called the evidence lower bound (ELBO). The gap is the KL divergence from $q$ to the true posterior, and it no longer reaches zero.

With priors on the parameters they become hidden variables too. The lab gives $\mu_v \sim \mathcal N(0, 1\,\text{m}^2)$, the precision $\tau = 1/\sigma^2 \sim \mathrm{Gamma}(10^{-3}, 10^{-3})$ and $\pi \sim \mathrm{Beta}(1, 1)$. It uses the mean-field family $q(z)\, q(\mu)\, q(\tau)\, q(\pi)$, in which every factor is independent of the others. Each factor's best form, with the others fixed, is $\log q_j = \mathbb E_{-j}[\log p(x, \text{all})] + \text{const}$, and here every factor stays in the family of its prior. The labels get

$$
\log \rho_i \propto \mathbb E[\log \pi] + \tfrac12 \mathbb E[\log \tau] - \tfrac12 \mathbb E[\tau]\big((d_i - m_v)^2 + s_v^2\big),
$$

against $\mathbb E[\log(1-\pi)] - \log 2T$ for the uniform part. The surface position gets $q(\mu_v) = \mathcal N(m_v, s_v^2)$ with

$$
s_v^{-2} = 1 + \mathbb E[\tau] \textstyle\sum_{i \in v} \rho_i, \qquad m_v = s_v^2\, \mathbb E[\tau] \textstyle\sum_{i \in v} \rho_i d_i,
$$

where the 1 is the prior's precision in m⁻². The precision gets a Gamma and $\pi$ a Beta, from the same sums. Each update is a coordinate ascent on the ELBO, so the ELBO never falls, and the lab checks that.

A mean-field posterior is usually too narrow. Factorising $q$ ignores the dependence between $\mu_v$ and the labels of its distances, and minimising $\mathrm{KL}(q \,\|\, p)$ prefers a $q$ that sits inside the posterior over one that covers it (Bishop, 2006, §10.1). The lab measures that on synthetic voxels: the share of true positions inside the 95 % interval of $q(\mu_v)$.

## 21.6 Online and incremental EM

A streaming system sees each sweep once. Online EM (Neal and Hinton, 1998; Cappé and Moulines, 2009) keeps running sums of the sufficient statistics, here $\sum r_i$, $\sum r_i d_i$ and $\sum r_i d_i^2$ per voxel. Each new batch's E-step uses the current parameters, its statistics are added to the sums, and the M-step is recomputed from them. Old responsibilities are never revisited. With step sizes $\gamma_t$ that satisfy $\sum \gamma_t = \infty$ and $\sum \gamma_t^2 < \infty$, and with data that are stationary over the stream, online EM converges to a stationary point of the batch likelihood.

A walk is not stationary in that sense. The early sweeps of a voxel are made with parameters fitted to few data, and their responsibilities are never corrected. The lab measures how far one pass in sweep order ends from the batch solution. With $\pi$ held at 1 every responsibility is 1, the sums are those of Chapter 18's running mean, and the online result must equal the batch mean exactly. Check O1 tests that.

## 21.7 The signed distance average as a maximum-likelihood estimate

Suppose the distances of voxel $v$ are independent, $d_i = \mu_v + \varepsilon_i$ with $\varepsilon_i \sim \mathcal N(0, \sigma_i^2)$. The log-likelihood is

$$
\log p(d \mid \mu_v) = -\sum_{i \in v} \frac{(d_i - \mu_v)^2}{2\sigma_i^2} + \text{const},
$$

and setting its derivative to zero gives

$$
\hat\mu_v = \frac{\sum_{i \in v} w_i d_i}{\sum_{i \in v} w_i}, \qquad w_i = \sigma_i^{-2}.
$$

This is weighted least squares, and with equal variances it is the plain mean that Chapter 18 fuses. The running update of truncated signed distance fusion, $D \leftarrow (W D + w d)/(W + w)$ with $W \leftarrow W + w$, computes the same quantity one observation at a time. The weight of a voxel is the total precision of its estimate, and $\hat\mu_v$ has variance $1/\sum w_i$. This is the relation under which Chapter 20's static curve should fall with slope −0.5.

The derivation needs three assumptions, and each is one that Chapter 20 found broken on real data:

- every distance is a measurement of the same surface. Mixed pixels, second surfaces and foreground returns are not
- the noise has zero mean. A range bias, or a pose error shared by many sweeps, does not average out
- the distances are independent. Neighbouring voxels share rays, and one ray updates several voxels

The models of Sections 21.2 to 21.5 relax the first assumption only.

## The lab

`labs/ch21/em.py` refits the voxels of Chapter 20's region, the 2 × 2 block of 25 m squares with the most returns. Each 5 cm voxel holds the signed distances, within 15 cm, of every real return that Chapter 18's projective fusion sends to it: 712,839,375 distances in 14.7 million voxels. Five estimates of each voxel's surface offset $\mu_v$ are compared:

- gauss, the weighted mean of Section 21.7, which is Chapter 18's fusion
- mix, a Gaussian plus a uniform outlier component on $(-15, 15)$ cm, fitted by EM with a shared outlier share $\pi$
- t, a Student-t with a shared $\nu$, fitted by ECM with the Newton step for $\nu$ checked
- vb, the mixture with priors, fitted by mean-field variational EM
- online, the mixture fitted in one pass over the sweeps in time order

$\sigma$ is fixed at 2 cm, the precision the QT64's manual gives, for every model except vb, which has a prior on it. The first smoke run showed why: with $\sigma$ free, the likelihood is unbounded (Section 21.3). Each fitted voxel grid is meshed and scored as in Chapter 18, with precision and recall at 5 cm and paired standard errors from a bootstrap over 10 m blocks.

```bash
python -W error -m labs.ch21.em runs --smoke     # 60 sweeps, 12.0 million distances, 18 minutes, 4.2 GB
python -W error -m labs.ch21.em runs             # all sweeps, 3 h 53 min, 26.6 GB
python -W error -m labs.ch21.diag_split runs     # cause test for the run-to-run differences of Section 21.3
```

The E-step runs on 8 threads. The voxels are sorted once and cut into 64 fixed blocks at voxel boundaries, and each block's sums are computed with `np.add.reduceat`. The blocks do not depend on the thread count, so neither do the results. On 4 million synthetic distances this gave the same iterations and log-likelihoods as the first, single-threaded version, to $10^{-15}$, and ran 1.4 to 5.6 times faster.

The checks, written before the first run, all pass on the full run:

| check | what it tests | full run |
|---|---|---|
| K1 | EM and ECM recover a synthetic mixture ($\mu$ 13 mm, $\sigma$ 10 mm, $\pi$ 0.8) and a t ($\nu$ 4) | $\mu$ 12.95 mm, $\sigma$ 10.03 mm, $\pi$ 0.802; $\nu$ 4.006 |
| K2 | gauss equals Chapter 18's fused value in every voxel to $10^{-9}$ m | $6\times10^{-16}$ m |
| K3 | log-likelihood (EM, ECM) and bound (VB) never fall, synthetic and real | never fell |
| O1 | streaming Gaussian equals the batch mean to $10^{-12}$ m | $5\times10^{-16}$ m |
| A1 | distances counted equal Chapter 18's total weight | 712,839,375 both |
| R1 | gauss triangles per square equal Chapter 18's | equal in all four |

The full-run results, against gauss:

| model | precision | recall | median vertex error | Δ precision | Δ recall |
|---|---|---|---|---|---|
| gauss | 0.6287 | 0.8602 | 35.9 mm | | |
| mix | 0.6109 | 0.8763 | 38.6 mm | −0.0178 (0.0011) | +0.0161 (0.0022) |
| t | 0.6178 | 0.8707 | 37.6 mm | −0.0109 (0.0006) | +0.0105 (0.0014) |
| vb | 0.6067 | 0.8717 | 45.4 mm | −0.0220 (0.0011) | +0.0115 (0.0016) |
| online | 0.5270 | 0.8544 | 54.1 mm | −0.1017 (0.0086) | −0.0058 (0.0039) |

The robust models trade precision for recall. A likely mechanism, not tested here: they do not remove points from the map, they move a voxel's offset towards the majority of its distances. That places surface in voxels where the average had been pulled off by a few far distances. Some of that new surface is real (recall rises by 1 to 1.6 points), and some is not. Mix, t and vb also make 6 to 15 % more triangles than gauss. Before the run the lab predicted that mix and t would each change precision and recall by less than 0.01, based on Chapter 20's Huber result (precision unchanged, recall +0.0034). That prediction failed for both models, on both measures.

The fitted shares tell the same story. The mixture puts 62 to 75 % of the distances in the Gaussian component, depending on the square. The t fits $\nu$ between 1.4 and 1.9, a tail far heavier than a Gaussian's. At $\sigma$ = 2 cm, between 25 and 38 % of the distances look like outliers to the model. A uniform component describes them crudely, since second surfaces and mixed pixels sit at particular distances rather than spread evenly over 30 cm.

None of the EM, ECM or variational fits met the tolerance of $10^{-10}$ in relative log-likelihood. Every one stopped at the cap of 300 iterations, in every square. The bound was still rising at the cap, consistent with the slow linear rate of Section 21.3 when the hidden variables hold most of the information. The online fit, a single pass, is the extreme case of stopping early, and it is the worst by far.

The variational posterior for $\mu$ is too narrow. On 1,000 synthetic voxels of 20 distances each, its 95 % interval covered the truth 92.2 % of the time, as predicted before the run: mean-field factorisation ignores the dependence between $\mu_v$ and the shared $\pi$. Newton's method for $\nu$ started from 200 lowered the likelihood once and ran to $\nu$ = 0.05 without the step check. With the check, the likelihood never fell and $\nu$ reached 4.006.

## Exercises

1. Recover a one-dimensional range mixture by batch EM, ECME and variational EM. Use 100,000 distances from $0.8\,\mathcal N(13\,\text{mm}, 10\,\text{mm}) + 0.2\,\mathcal U(-15, 15\,\text{cm})$, and plot each method's log-likelihood or bound against the iteration.
   *Answer: all three recover the parameters, and every curve rises at every step. The lab's synthetic check gives the numbers*
2. Start the Newton step for $\nu$ at 200 on Student-$t$ data with $\nu = 4$, once with the step check and once without. Where does monotonicity fail?
   *Answer: without the check the first step overshoots and lowers the log-likelihood, and $\nu$ runs to the lower clip. With it, steps are halved four times in all and $\nu$ reaches 4.006. The lab records both runs*
3. Show that EM for the voxel model with $\sigma$ estimated has no maximum to converge to.
   *Answer: put $\mu_v = d_j$ for one $j$ in a voxel. Then $\mathcal N(d_j; \mu_v, \sigma^2) = 1/\sqrt{2\pi}\sigma \to \infty$ as $\sigma \to 0$, while every other term stays at least $(1-\pi)/2T > 0$*
4. A voxel has distances 10, 12 and 50 mm. Compute the plain mean and, with $\nu = 4$ and $\sigma = 20$ mm, the Student-$t$ weights at that mean. Which distance loses weight?
   *Answer: the mean is 24 mm. The squared residuals over $\sigma^2$ are 0.49, 0.36 and 1.69, so the weights are $5/4.49 = 1.11$, $5/4.36 = 1.15$ and $5/5.69 = 0.88$. The 50 mm distance loses weight, though not much at this $\sigma$*
5. Why does the online pass with $\pi$ held at 1 reproduce the batch mean exactly, and why does it not with $\pi$ estimated?
   *Answer: with $\pi = 1$ every responsibility is 1 whatever the parameters, so the running sums equal the batch sums. With $\pi$ estimated, each responsibility depends on the parameters at the time its sweep arrived, and those are never revised*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Dempster, A. P., Laird, N. M. and Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society B* 39(1), 1–38. [I]
- Wu, C. F. J. (1983). On the convergence properties of the EM algorithm. *Annals of Statistics* 11(1), 95–103. [P]
- Meng, X.-L. and Rubin, D. B. (1993). Maximum likelihood estimation via the ECM algorithm: a general framework. *Biometrika* 80(2), 267–278. [P]
- Liu, C. and Rubin, D. B. (1994). The ECME algorithm: a simple extension of EM and ECM with faster monotone convergence. *Biometrika* 81(4), 633–648. [I]
- Neal, R. M. and Hinton, G. E. (1998). A view of the EM algorithm that justifies incremental, sparse, and other variants. In Jordan, M. I. (ed.), *Learning in Graphical Models*, 355–368. [P]
- Cappé, O. and Moulines, E. (2009). On-line expectation–maximization algorithm for latent data models. *Journal of the Royal Statistical Society B* 71(3), 593–613. [I]
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, chapters 9 and 10. Springer. [I]
- Curless, B. and Levoy, M. (1996). A volumetric method for building complex models from range images. *SIGGRAPH*. The running average of Section 21.7. [P]

## State of this chapter

Smoke run (60 sweeps, 12.0 million distances): K1, K2 ($2\times10^{-16}$ m), K3, O1 ($1\times10^{-16}$ m), A1 and R1 PASS, no warnings. On the smoke region every robust model lowered precision against gauss, by 0.0008 to 0.0055.

Full run: all six checks PASS (table above), no warnings. VB coverage 92.2 %, below 95 % as predicted. The prediction that mix and t change precision and recall by less than 0.01 FAILED (mix −0.018 and +0.016, t −0.011 and +0.011). Every iterative fit stopped at the 300-iteration cap.

History. The first smoke run left $\sigma$ free. It collapsed to 0.001 mm in EM, ECM and the online fit, and the variational prior $\mathcal N(0, 0.1^2)$ shrank the offsets by 3.5 mm. $\sigma$ was then fixed at 2 cm, the variational prior widened to $\mathcal N(0, 1)$, and the collapse kept as a synthetic demonstration. The second smoke run failed K2 by $7.45\times10^{-9}$ m because the distances were stored in float32, half a unit in the last place at 0.15 m. They are now float64, and K2 passes at $2\times10^{-16}$ m. The single-threaded full run was stopped by hand after its first square. Its estimated 15 hours led to the threaded E-step, which changed the mixture's $\pi$ in the fifth digit. `diag_split.py` traced that change to multimodal voxels (Section 21.3). The threaded full run was stopped by its 20 GB memory limit after the first square and rerun at 26 GB, its peak being 26.6 GB.

Re-run from a clean clone of commit `13cc365` (smoke, `diag_split.py`, full run, tests). Every number in `em.json` and `diag_split.json` matched the first run exactly, timings aside, and the run records show a clean working tree. The records in `results/ch21` come from that clone. Its memory scope reached its 30 GB limit, file cache included, without failing. The test suite passed, 89 tests.
