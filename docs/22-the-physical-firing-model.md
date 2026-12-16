# 22. The physical firing model

Every map in Parts D and E was built from points. A point is what is left of a firing after the sensor has decided that an echo was there, merged whatever arrived too close together, and thrown away the rest. Part F models the firing instead. This chapter writes down that model: what one firing reports, what the map must contain to explain it, and the probability of each report. Chapter 23 fits it on synthetic data. Chapter 25 fits it on the walk.

The model is a design, not an established method. Its assumptions are written as tests, and the lab runs every test that the recording allows.

## 22.1 The observation

One firing is one laser pulse of one channel at one azimuth. The QT64 runs in dual-return mode, first and last (Chapter 6, Section 6.4), so a firing reports one of three events:

- nothing, which leaves no point in the recording and shows only as a gap in the grid of 600 firings per ring and turn (Chapter 11)
- one echo, which the recording stores twice with identical range: 95.7 % of the two-point slots in Chapter 6
- two echoes, a first and a last, the nearer stamped first in every one of the 424,017 differing pairs Chapter 6 found

The firing also has an origin and a direction, from the reference trajectory and the channel's elevation, and a footprint. The manual gives no beam divergence, so the footprint is a parameter that Part F estimates. In the model, the footprint is a set of $K$ sub-rays around the nominal direction, with weights $a_k$ summing to one. Each sub-ray stands for the share of the beam's energy that travels in its direction.

A firing with more than two surfaces on its beam reports at most two of them, the first and the last. Echoes in between are lost. The model has to account for them anyway, because they absorb light and so decide whether the last echo is detected.

## 22.2 The map

The map is a sparse grid of surface elements. Element $j$ carries four quantities:

$$
\theta_j = (d_j, e_j, \beta_j, t_j).
$$

- $d_j$, the signed distance of Chapters 18 to 21, places the surface inside its voxel
- $e_j \in [0, 1]$, its latent existence, is the probability that a surface is there at all
- $\beta_j \ge 0$, its effective backscatter, is the share of incident light it sends back towards the sensor, with reflectance and the receiver's gain folded in
- $t_j \in [0, 1]$, its transmittance, is the share of light that passes through it

Three materials of the college show why all four are needed. A dark stone wall has $e = 1$, small $\beta$ and $t = 0$: it is there, it returns little, and nothing behind it is seen. A glass pane has $e = 1$, very small $\beta$ and $t$ near 0.9: a beam crosses it and returns from the room behind. A hedge has no single surface. It is several elements in depth, each with $t$ around one half, so that some sub-rays stop at the front leaves and others reach the inner ones. An occupancy map (Chapter 17) gives each of these one number, and a TSDF gives it one surface. Neither can say that a firing was expected to return from behind the glass.

Existence is kept apart from transmittance because they predict different things over time. A surface that exists with $e = 0.5$ is there in about half of the walks, like a parked bicycle. A surface with $t = 0.5$ is there in every walk and passes about half of the light every time, like a hedge.

## 22.3 Crossings, transmittance and returned signal

Along sub-ray $k$ the map gives an ordered list of the surface elements it crosses, at ranges $r_1 < r_2 < \dots$. Light reaching element $j$ has passed every element in front of it twice, once out and once back, so the two-way transmittance up to $j$ is

$$
T_{jk} = \prod_{i < j,\ i \text{ on } k} t_i^2 .
$$

The power returned by element $j$ follows the LiDAR range equation for an extended target (Jelalian 1992). The target fills the sub-ray's share of the beam, so the received power falls with the square of the range:

$$
S_j = \frac{\beta_j \cos\alpha_j}{r_j^2} \sum_k a_k\, w_{jk}\, T_{jk},
$$

where $\alpha_j$ is the angle of incidence and $w_{jk}$ is the share of sub-ray $k$ that element $j$ covers. The cosine is Lambert's law. Chapter 6 measured how the recorded intensity falls with incidence on the surveyed walls (from 217 at 0–15° to 33 at 75–90°, at 6–10 m). That is evidence for a falling term, not for the cosine in particular, and the intensity is a processed value that saturates at 255 within 4 m. Part F therefore does not fit $\beta$ to intensity. It fits $\beta$ to which events occur.

## 22.4 How the receiver forms echoes

The receiver does not see surfaces. It sees one waveform, the sum of the pulses that come back. With a Gaussian pulse of standard deviation $\sigma_p$, measured in range, the waveform of the detected returns is

$$
f(x) = \sum_j S_j \exp\!\left(-\frac{(x - r_j)^2}{2\sigma_p^2}\right),
$$

and the receiver reports a local maximum of $f$ as an echo. Full-waveform laser scanners record $f$ and fit Gaussians to it (Wagner et al. 2006). The QT64 reports only the peaks.

Two returns closer than the pulse can resolve merge into one echo. For two equal pulses the sum has one maximum when their separation is at most $2\sigma_p$, and two otherwise. The second derivative of $f$ at the midpoint changes sign exactly there. The merged echo is reported at the midpoint. With unequal heights the merged peak moves towards the stronger return, and the separation at which the pair splits grows. That shift is how a merged echo ends up between two surfaces.

This is a different effect from mixing across the footprint. Mixing happens when sub-rays land on different surfaces. Whether their returns then merge or stay apart is decided in the receiver, by their separation and heights. A wall edge with the beam half on the wall and half on the wall 3 m behind gives two separate echoes. A window reveal 10 cm deep gives one merged echo between the two.

Chapter 6 found no two echoes of one slot closer than 0.31 m among every 20th sweep. If that is where equal pulses split, $\sigma_p$ is about 0.155 m, a pulse of about 1 ns standard deviation. The lab measures the smallest separation over every sweep.

## 22.5 Detection and range noise

An echo is reported only if its signal clears the receiver's threshold. Noise makes this a probability rather than a step. The model uses

$$
P(\text{detect} \mid S) = \Phi\!\left(\frac{\ln S - \ln S_0}{s}\right),
$$

with threshold $S_0$ and spread $s$. Taking the logarithm of the signal makes the curve symmetric in decibels, which is how detection thresholds are usually given.

The reported range of a detected echo is its peak plus Gaussian noise. Chapter 6 measured the noise along the beam on surveyed planes as about 1.2 cm at normal incidence, rising to between 1.6 and 2.9 cm beyond 75°. So the model lets the noise depend on range and incidence, $\sigma_r(r, \alpha)$, and Chapter 24 asks whether the data can separate the two.

## 22.6 Sources the map does not hold

Two kinds of event cannot be explained by mapped surfaces.

A foreground object is something on the beam that the map does not hold: a person walking past, a branch moving in the wind, a bicycle that left. It returns light at its own range, and it blocks part of the light to everything behind it. The model gives it a probability per firing, a range distribution between the sensor and the first mapped surface, a backscatter and a transmittance. It has no identity over time. The same person seen by a hundred firings is a hundred independent foreground events. Tracking objects is the subject of Chapter 38.

Clutter is a detection with no physical cause on the beam, such as a noise spike crossing the threshold, or an echo of a previous pulse arriving late. It does not attenuate anything. The model gives it a probability per firing and a range spread over the whole working range.

The beam model of Thrun, Burgard and Fox (2005, Section 6.3) has the same structure: a measured range is a mixture of a hit on the expected surface, an unexpected object in front of it, a maximum-range reading and random noise. The model here extends it in two ways. It works with events of zero, one or two echoes, not with one range. It also derives the hit probability from existence, backscatter and transmittance, rather than taking it as a free weight.

## 22.7 The probability of a reported event

Write $E$ for the reported event: $\varnothing$, one echo at $\rho$, or first and last at $\rho_1 < \rho_2$. Write $H$ for the hidden configuration: which elements exist, whether there is a foreground object and where, whether there is clutter and where, and which returns are detected. Given $H$, the echoes are determined: the waveform of the detected returns has a set of peaks $p_1 < \dots < p_m$. The firing reports nothing if $m = 0$, one echo at $p_1$ if $m = 1$, and $p_1$ and $p_m$ otherwise. The peaks between them are the intermediate detections, and the event does not depend on them. Range noise is then added to what is reported.

The probability of the event sums over the hidden configurations:

$$
p(E \mid \theta) = \sum_H P(H \mid \theta)\; p(E \mid H).
$$

Here $p(E \mid H)$ is 1 or 0 for $E = \varnothing$, a Gaussian density in $\rho$ for one echo, and a product of two Gaussian densities for two echoes.

The probabilities of the three kinds of event sum to one. The proof is short.

1. $P(H \mid \theta)$ is a product of independent factors: existence $e_j$ or $1 - e_j$ for each element, the foreground and clutter probabilities, and for each return its detection probability $P(\text{detect} \mid S)$ or its complement. Detection is independent given the signals, and the signals are fixed once existence, foreground and clutter are fixed. Summing the detection factors over both outcomes of each return gives one, then the same holds for foreground and clutter, then for existence. So $\sum_H P(H \mid \theta) = 1$.
2. For each $H$ exactly one kind of event happens, because the number of peaks $m$ is 0, 1, or at least 2. The density $p(E \mid H)$ integrates to one over that kind's ranges: a Gaussian over $\rho$, a product of Gaussians over $(\rho_1, \rho_2)$. The product needs one remark. The recorded pair is ordered by time, so the event space is $\rho_1 < \rho_2$, while the product of two Gaussians lives on the whole plane. Their means differ by at least the merge distance, about 0.3 m, against noise of 2 cm, so the mass on the wrong side is below $10^{-20}$. The model assigns it to the swapped event, which keeps the total at exactly one.
3. Exchanging the finite sum over $H$ with the integral over ranges gives $\sum_{\text{kinds}} \int p(E \mid \theta)\, dE = \sum_H P(H \mid \theta) = 1$.

Summing out the intermediate detections is what makes the last echo informative. A last echo at 12 m behind a first echo at 8 m says that everything between them let enough light through, twice, for 12 m to be reached and detected. Each element in between has to have been either absent, transmissive, or present but not detected. That is evidence about the hedge's inner leaves even when none of them is reported.

## 22.8 Systematic range error

Chapter 6 found the median residual from the survey at −2.0 cm at 2–4 m and +3.2 cm beyond 25 m. Part of that is the reference trajectory's error, which the chapter could not separate. The model gives the reported range a mean of

$$
\mathbb E[\rho \mid p] = p\,(1 + \kappa) + b + c\left(\frac{1}{\cos\alpha} - 1\right),
$$

a scale $\kappa$, an offset $b$, and an incidence term $c$ that is zero at normal incidence. This is the conditional systematic error: it depends on the echo's own range and incidence. Chapter 24 asks which of these terms the walk can identify, given that trajectory error mimics both scale and offset.

## 22.9 Assumptions, stated as tests

The model rests on three assumptions about the receiver.

Echo order is preserved: the earlier-stamped echo of a pair is the nearer. If this failed, the event would not say which echo came from the first surface. The lab counts the pairs that differ by more than 10 cm and requires the earlier one to be the nearer in at least 99.9 %.

A coinciding pair is one echo: when the two ranges of a slot are identical, the sensor reported one echo twice, not two surfaces that happen to be at the same range. One echo reported twice has the same intensity in both copies. Two surfaces would almost never match in both range and intensity. The merge model adds a second prediction: there should be no pairs a few centimetres apart, because two returns that close merge. The lab requires at least 99 % of identical-range pairs to have identical intensity, and fewer than one pair in 100,000 to be between 0.1 mm and 25 cm apart.

Detections are independent given their signals. This cannot be tested on the walk. Testing it needs repeated firings at the same signal, from a static sensor looking at a static scene, and the walk never stands still for more than 2.8 s (Chapter 21). The model therefore uses it as an assumption. Chapter 25 checks a consequence: if neighbouring firings' detections are correlated beyond what the map explains, the fitted existence values of small surfaces will be overconfident.

## 22.10 What the model needs from the data

The model needs, for every firing, the origin, direction, and event. Chapter 11 supplies origins and directions for every return, and the event for every slot that has a return. It cannot supply the event "nothing" with certainty. A slot without points is either a firing that produced no echo, or one whose echoes the driver filtered. The recording does not record which. The lab counts the slots that hold only one point. Since the sensor reports echoes in pairs, such a slot means the driver removed one echo of a pair. Removal therefore exists, and nothing bounds how often it removes both.

The decision, written before the lab ran: the no-echo term is not part of the main model of Part F, because empty firings cannot be separated from filtered points. It is kept for an ablation in Chapter 25, which reports what changes when it is added. Losing it costs evidence about free space, the sky over the quad above all (69 % of the top channels' firings return nothing, Chapter 6). Free-space evidence from beams that did return is unaffected.

## The lab

`labs/ch22/firing_model.py` has two parts. The first builds the event probabilities of Section 22.7 for one firing with up to three surface elements, four sub-rays, a foreground object and clutter, and checks them. The second reads the raw sweeps in the sensor frame, with no poses and no survey, and tests the assumptions of Section 22.9. Every check was written in the module before its first run. The smoke run uses every 20th sweep and fewer synthetic firings. It passed every check, and so did the full run.

In the first part, foreground objects and clutter sit at one of 16 equally likely ranges rather than anywhere in an interval. This keeps the enumeration over hidden configurations finite and exact. A continuous range is the limit of finer spacing, and it changes nothing in the proof.

The checks of the first part:

- M1: on 2,000 random firings, the probabilities of no echo, one echo and two echoes sum to one within $7.7 \times 10^{-14}$, and the one-echo range density integrates to its class probability within $8 \times 10^{-15}$
- M2: a separate sampler draws existence, foreground, clutter, detections and noise for 400,000 firings of each of 12 random configurations. It finds the waveform's peaks on one grid for all pulses at once, where the exact code walks through groups of nearby pulses. The class frequencies agree with the exact probabilities in every configuration (smallest chi-square p-value 0.052), and so do the one-echo ranges (smallest Kolmogorov–Smirnov p-value 0.052)
- M3: for 1,000 separations of two equal pulses, the echo finder reports one peak exactly when the separation is at most $2\sigma_p$, at the midpoint to $3 \times 10^{-15}$ m
- M4: one opaque element with existence 0.7 at 10 m gives P(nothing) = 0.300450 by enumeration and by hand, $1 - e\,P(\text{detect} \mid S)$, equal to $10^{-16}$

M2 is the check that carries weight. M1 confirms that the enumeration is internally consistent. M2 confirms that the enumeration computes the probabilities of the process it claims to describe, using code that shares only the signal and the peak definitions with it.

The three materials of Section 22.2, placed at 8 m, give these events:

| Map at 8 m | P(nothing) | P(one echo) | P(two echoes) | Mean range of one echo |
|---|---:|---:|---:|---:|
| dark stone wall ($\beta$ 0.02, $t$ 0) | 0.019 | 0.981 | 0 | 8.00 m |
| glass pane ($\beta$ 0.002, $t$ 0.92), wall 2 m behind | $2 \times 10^{-13}$ | 0.994 | 0.006 | 10.00 m |
| hedge, three elements 0.4 m apart ($t$ 0.5 each) | $4 \times 10^{-19}$ | $4 \times 10^{-11}$ | 1.000 | 8.00 m |

The glass pane is invisible: its own return is too weak to be detected, and the single echo comes from the wall behind it. A TSDF fed with these echoes would carve the glass away as free space. The hedge almost always gives two echoes, from its front and its back leaves. The middle element is never reported but still decides how much light reaches the back.

The second part reads all 6,828 sweeps, 396,712,789 returns, in 61 s on ten processes. The two checks:

- D1, echo order preserved: of the 8,494,704 pairs that differ by more than 10 cm, the earlier-stamped echo is the nearer in all but 6, a share of 0.9999993
- D2, a coinciding pair is one echo: all 189,860,073 pairs with identical range also have identical intensity, and 39 of 198,354,796 pairs ($2 \times 10^{-7}$) are between 0.1 mm and 25 cm apart

The count of empty slots, 63,837,207 of 262,195,200, is the number Chapter 11 found with its own reader. 3,197 slots hold one point only: in those, the driver removed one echo of a pair.

Section 22.4 inferred the pulse width from the smallest separation Chapter 6 had seen in every 20th sweep, 0.31 m. Over every sweep, the smallest separation is 1.2 cm, set by the 39 close pairs. These pairs do not behave like merged echoes:

- they are faint: in 37 of the 39 both echoes have intensity below 62
- they come from the upward channels 28 to 63
- 32 of the 39 fall in sweeps 4,821 to 6,418
- in 13 of them the earlier-stamped echo is the farther, which never happens among pairs more than 10 cm apart except in 6 of 8.5 million

Echoes of airborne particles or overhead leaves would fit, but this was not tested. Without these 39 pairs, the separations rise smoothly from about 0.3 m to a plateau at 1.1 m (Figure 22.1). One pair in 100,000 is closer than 0.23 m, one in 1,000 closer than 0.58 m. A sharp cut-off at $2\sigma_p$ would hold only for equal pulses. Unequal pulses must be farther apart to split, which spreads the onset. So the data support $\sigma_p$ near 0.15 m but do not pin it down. Chapter 23 fits it.

<figure markdown>
<picture>
<source srcset="../assets/ch22/separation-dark.webp" media="(prefers-color-scheme: dark)">
<img src="../assets/ch22/separation.webp" alt="Histogram of the separation between the two echoes of a slot over all sweeps, log scale. A handful of slots lie below 0.3 m; from 0.3 m the count rises steeply to about 20,000 per centimetre near 1.1 m and then stays nearly flat to 3 m. A dashed line marks 0.31 m.">
</picture>
<figcaption><b>Figure 22.1.</b> Separation of the two echoes of a slot, all 6,828 sweeps, slots per 1 cm. The dashed line is where two equal Gaussian pulses of 0.155 m would split.</figcaption>
</figure>

## Run it yourself

```bash
SPIRES_ROOT=<dataset root> python -W error -m labs.ch22.firing_model runs/ch22/firing --smoke
SPIRES_ROOT=<dataset root> WORKERS=10 python -W error -m labs.ch22.firing_model runs/ch22/firing
python labs/ch22/chart.py runs
```

The lab reads only the raw sweeps. The full run took 7 minutes 24 s on the course's compute server with ten processes, and the smoke run about one minute.

| File and key | Value |
|---|---|
| `ch22/firing/full/firing_model.json`, `D1.pairs_differing` | 8494704 |
| `ch22/firing/full/firing_model.json`, `D2.close_0p1mm_to_25cm` | 39 |
| `ch22/firing/full/firing_model.json`, `measured.slots_empty` | 63837207 |
| `ch22/firing/full/firing_model.json`, `M4.exact` | 0.300450 |

## Exercises

1. A firing crosses a hedge of two elements, each with transmittance 0.5, before a wall. What share of the light that would reach the wall with no hedge in front reaches it and comes back?

   *Answer: each element passes half the light on the way out and half on the way back, so $0.5^2 \times 0.5^2 = 0.0625$. The wall returns one sixteenth of its unobstructed signal.*

2. Two returns at 6.0 m and 6.2 m have equal heights, and $\sigma_p$ = 0.155 m. How many echoes does the receiver report, and where?

   *Answer: one, because 0.2 m is less than $2\sigma_p$ = 0.31 m. It is reported at the midpoint, 6.1 m: a point on neither surface.*

3. In Exercise 2 the far return is three times as strong. Does the merged echo move towards 6.0 m or 6.2 m? Check with `echoes([6.0, 6.2], [1, 3])`.

   *Answer: towards 6.2 m, the stronger return. The weighted sum's maximum lies nearer the larger pulse.*

4. Why does the event probability of a last echo at 12 m depend on surfaces between 8 m and 12 m that were never reported?

   *Answer: the light reached 12 m only by passing those surfaces twice, and each of them was either absent, transmissive, or present but undetected. Each possibility has a probability, and the event sums over all of them (Section 22.7).*

5. Chapter 6 found 170 slots with one point in every 20th sweep, and this lab finds 3,197 over all sweeps. Do the two agree?

   *Answer: yes. Every 20th sweep is 342 of 6,828 sweeps, so 170 scales to 170 × 6,828 / 342 = 3,394. A count of 170 has a Poisson standard error of about 13, which scales to about 260, and 3,197 is 197 below the scaled value: within one standard error.*

6. Why does the model not use the empty slots, although they carry evidence of free space?

   *Answer: an empty slot is either a firing with no echo or a firing whose echoes the driver filtered, and the 3,197 single-point slots prove that filtering occurs. Treating filtered slots as empty would claim free space where a surface was seen (Section 22.10).*

## References

- Hesai Technology. *QT64 user manual*, editions Q01-en-220410 and Q01-en-241210. Dual return, firing times
- Jelalian, A. V. (1992). *Laser Radar Systems*. Artech House. The range equation for extended targets
- Thrun, S., Burgard, W., Fox, D. (2005). *Probabilistic Robotics*. MIT Press. Section 6.3, the beam model of range finders
- Wagner, W., Ullrich, A., Ducic, V., Melzer, T., Studnicka, N. (2006). Gaussian decomposition and calibration of a novel small-footprint full-waveform digitising airborne laser scanner. *ISPRS Journal of Photogrammetry and Remote Sensing* 60(2), 100–112. [doi:10.1016/j.isprsjprs.2005.12.001](https://doi.org/10.1016/j.isprsjprs.2005.12.001)

## State of this chapter

| Item | Status |
|---|---|
| 22.1–22.8 | the model written out, with the proof that the event probabilities sum to one |
| 22.9 | echo order and the one-echo reading of coinciding pairs tested on all sweeps and passed. Independence of detections cannot be tested on the walk |
| 22.10 | no-echo term left out of the main model, decided before the run |
| Lab | M1–M4, D1 and D2 pass on the smoke and the full run. The pulse width read from the smallest separation in Section 22.4 is not supported by all sweeps: 39 pairs lie closer, and their cause was not tested |
| Figures | Figure 22.1, light and dark |
| Re-run from a clean clone of commit `4aad779` | smoke and full results identical in every digit to the first run; only timings differ. Records in `results/ch22` |
