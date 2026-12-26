"""Chapter 23 lab: a batch reference implementation of the firing model, fitted by generalised EM on synthetic data.

    python -W error -m labs.ch23.batch OUT_DIR [--smoke]

The scene is a 20 m courtyard built from planes cut into square surface elements of side V: the ground, a stone wall
with a glass window and a room wall behind it, a hedge of three thin layers, and a bin that exists in this walk with
probability 0.5. Each element j has an offset d_j along its normal (the signed distance of Section 22.2), existence,
backscatter beta_j and transmittance t_j. A sensor with the QT64's channel elevations and 0.6 deg firing step stands at
a few places along a path; each firing has K = 4 sub-rays on a cone of half-angle DELTA.

The model is Chapter 22's with two changes, both stated in the chapter: clutter is a detection at a uniform range that
never merges with another echo (so its range integrates out in closed form), and the foreground object takes one of
NQ = 8 equally likely ranges in front of the first element. Range noise sigma and the range-error terms
(scale, offset, incidence) are estimated.

The bound. Existence is shared by all firings of the walk, so it gets a mean-field factor q(z_j) = Bernoulli(eps_j)
with prior 0.5. Given z, everything else on a firing (foreground, clutter, which returns are detected) is summed out
exactly, so
    L = sum_f sum_z q(z) log p(E_f | z, theta) + sum_j E_q[log p(z_j)] + H(q(z_j))   <=   log p(E | theta).
One iteration: (1) the E-step stores, per firing, log p(E_f | z) for every existence pattern of its elements, the
responsibilities over its hidden sources and the gradient of its complete-data log-likelihood; (2) coordinate ascent
on eps from the stored tables, accepted only if L rises; (3) M-steps: per element a Newton step on (d, log beta,
logit t) with the outer-product (BHHH) Hessian of the per-firing gradients, each step capped at 5 cm, 1 and 2;
weighted least squares for the
range-error terms and sigma; closed forms for the foreground and clutter probabilities; (4) the bound recomputed with
the crossings re-derived for the new offsets. Three blocks are moved one after the other: the offsets d, then log
backscatter and logit transmittance, then the globals. The two element blocks are accepted element by element:
elements are coloured so that no two of a colour share a firing, one colour moves at a time, and an element keeps its
step if the bound summed over its own firings (before and after the move) does not fall, else the step is halved (d up
to 4 times, the others up to 8). Two pending elements that share a firing in a round both wait for the next round, so
each element's change is exact. The globals take one step, halved up to 8 times, starting at twice the step last
accepted. Any block whose full recomputed bound falls keeps its old values.

Checks, written before running:
 B1 (theory) L never falls between iterations by more than 1e-9 of its size
 B2 (independent: finite differences) the analytic gradient of L with respect to 60 random continuous parameters
    agrees with a central difference (step 1e-6) to a relative error of 1e-4 or 1e-6 absolute
 B3 (recovery, generator 1: the model's own likelihood) for elements with at least 20 firings that reach them, at least
    90 % of the estimated offsets, log backscatters and transmittances lie within 3 standard errors of the truth, the
    errors being the Cramer-Rao bound at the true parameters (inverse of the outer-product information, computed before
    the fit); and existence is classified correctly (eps > 0.5 against the drawn z) for at least 95 % of them
 B4 (recovery of globals) foreground and clutter probabilities within 3 standard errors (binomial), range-error terms
    and sigma within 3 standard errors of the WLS
Answerability gate, before the fit: every material except the bin must have at least 3 elements reached by 20
firings, or the run stops without a result.
Generator 2, an independent full-waveform simulator, is not run: none is installed (Section 23.5 says so).
Answerability: the bound standard errors are reported per element before the fit. B3 is answerable when the median
standard error of d is below the 5 mm the course uses as a scale for systematic effects, and the run states whether it
is.
Full: nine positions at x = 6 m, y = 2 to 18 m, every channel, the half circle facing the walls (172,800 firings).
SMOKE (--smoke): three of those positions (57,600 firings), up to 150 iterations (40 until the long diagnostic
showed 70 were needed; the convergence test stops a run earlier). Fewer positions cannot answer B3: from
one position a wall element 9 m away gets about 5 firings (Section 23.1 of the chapter gives the count).
Engines. The E-pass runs fast.py's compiled kernel by default. fast.py's check F1 compared it with the Python
reference on all 57,600 smoke firings at the initial and at the true parameters, with and without gradients: every
table and accumulated statistic agreed to 0.002 of a 1e-9 relative tolerance. One compiled process took 5.5-6.2 s a
pass, the reference 67-84 s on 20 processes. CH23_ENGINE=reference runs the reference.
History (22 Dec): two causes, each found by a test. diag_dof.py: sigma was the maximum-likelihood value RSS / sw, which
ignores the residuals used up by the fitted offsets (1,080 of 33,019 echoes in the truth-start smoke fit); with sw - p the
miss of -6.2 se becomes -1.8. The final sigma now uses sw - p. diag_basin.py: of the 1,738 by which the default fit lies
below the truth-start fit, about 1,250 come from firings through the hedge and most of the rest from ground elements whose
true offset is above 4 cm; they drifted the wrong way, went dark and out of existence, and their echoes became clutter.
Small steps cannot undo that. relocate() lets every element try distant values and keeps one only if the exact bound rises;
it uses the data alone. Rule for its first test, written before running (from the saved smoke-13 fit, 40 iterations):
the hypothesis "the search, not the model, fails B3" is supported if the bound passes 71,000 (truth start 71,549, smoke 13
69,810) and B3 passes. Result: bound 71,147, B3 FAIL (offsets 96.3 %, existence 96.0 %, backscatter 79.2 %, transmittance 69.1 %), B4 FAIL
on the incidence term alone (-3.7 se; it was -6.5; clutter +3.3 -> +0.8). Not supported as written. The remaining 402 lie in the hedge
(about 370, the layers' shares of light) and in lost ground elements. One of those stood 14 cm off, where no firing reached it, and
relocate() only moved elements that are reached: corrected, every element reached anywhere on the grid may move. B1 to B4 are unchanged. If supported, the verdict comes from a full run from the default start, and
a second scene with another random seed, on which nothing was tried, guards against tuning to this one.
History (26 Dec), how bounds are compared: the "bound at the truth" of the records, 71,447, leaves out the prior and entropy of
existence, which the bounds of the fits contain. On the same footing, over the elements that a firing reaches (the others only
carry their start value of eps, 0.9 or 0.99), the small scene gives: truth 70,445, fit from the truth 72,011, default fit of
17 December 70,074, the one continued with relocate() 71,411. A fit is expected to lie above the truth, by about half the
number of fitted parameters, so what counts is the distance to the fit from the truth: 1,937 and 600.
H_fine, rule written before its run: "the search is caught between jumps of the bound that lie closer together than the 1 cm
grid of relocate()". Test: continue the fit of 22 December (71,411) by 12 iterations, relocate(fine=True) at the first and the
seventh, no other search. Supported if more than half of the 600 is won, refuted below a quarter. Control: the same fit
continued by 31 iterations with the wide search won 153 (fix/continued_search_every_15.json).
Result: 267 of 600 won, 44 %: undecided. The verdict on the whole search comes from the second scene (seed 2301), on which
nothing was tried, written before its run: default start, 30 iterations with the wide search at the tenth, then 35 from
the saved fit with both searches at the first and the sixteenth. B3, B4 and joint.py's B3J, B4J judge it as they stand.
History: the first full run stopped before its first iteration: inverting one element's 3 x 3 information matrix at the
truth gave a negative variance (RuntimeWarning under -W error). The B3 standard errors now come from se_informative
(eigen-directions above 1e-12 of the largest), the same computation G1 already used; on every smoke element with a
well-conditioned matrix (condition number below 1e10, 545 of 581) it equals the inverse to 2.2e-8 relative (checked
before the rerun); it differs only where the condition number exceeds 1e12. The criterion is unchanged.
History (full run, 150 iterations, 6.8 h): B1 PASS; B2 FAIL on one of 60 parameters (offset of element 2103:
analytic -47,942, central difference -32,707,220). Cause test diag_b2.py (rule in its docstring): supported. In 10 of
the 322 firings reaching the element a sub-ray enters or leaves the element's cell between d - 1e-6 and d + 1e-6, so L
jumps inside the difference; without those firings the analytic gradient agrees to 8e-11 relative. L is not
differentiable where a sub-ray meets a cell edge; the analytic value is the derivative of the smooth piece. B2 stays
failed as written. diag_edge.py: the jumps are systematic at the start, where every offset is 0: 86 of 164,883
smoke sub-ray memberships change for a 1e-6 m move (stone wall, front hedge layer), none for -1e-6 m at the true offsets. B3 FAIL (offsets within 3 se for 96 % of 1,057 elements, log backscatter 82 %, transmittance 49 % of
104; existence right for 95.4 %); B4 FAIL (clutter probability +5.2 se, incidence term -6.5 se; the other four within
2 se). The fit's bound, 207,033, is 3,286 below the bound at the true parameters (210,319): the search ends short of
the maximum, so B3 and B4 do not test the estimator's error bars there. The truth-start fit does test them (23 Dec): outside
3 se lie 54 of 576 log backscatters, 7 of 123 transmittances and 11 of 576 offsets, where 1.6, 0.3 and 1.6 are expected.
The standard errors are too small or the estimates biased; B3 passes there because it allows 10 %.
History: smoke 13 (E-pass refreshed after existence steps): B1 PASS (no fall in 600 recorded bounds), B2 PASS. Bound
69,810 at the 150-iteration cap, still rising by about 0.02 per iteration, against the truth start's 70,208. B3 FAIL
(offsets 94.6 %, existence 95.2 %, backscatter 77.3 %, transmittance 72.4 %); B4 FAIL (pc +3.3, offset -3.0,
incidence -6.5 se; sigma, pf, scale within 3 se). Glass 26.3 mm off, every other material 0.4-2.4 mm.
Rule for the next cause test (diag_hedge, written before running): at the smoke-13 fit, set one material's lb, lt (and
then d) to the truth, others unchanged, and recompute the bound. If the bound rises for a material, the optimiser
stopped short there (search failure); if it falls, the fitted values are the likelihood's own (estimator bias or a
too-small se), and the B3 failure there is not an optimiser failure.
Result: the bound fell for every material (hedge front -17,853, back -11,270, middle -7,514, stone wall -5,743,
ground -3,622, room wall -71, glass -5.3 for lb, lt; adding d or the true existence changes little), and fell by 104
with the globals set to the truth. No single material's truth improves the fit, so the per-material search did not stop
short. Yet the truth start converges higher (70,208 against 69,810), so the better maximum differs from this one in
several materials and the globals at once. The B3 failures stay, cause not yet found.
History: smoke 12 (existence held 10 iterations) reached bound 69,478 (truth start 70,208) and was still rising at
150 iterations. B4: sigma, pf, scale within 3 se; pc 4.1, offset -7.0, incidence -8.5 se. B3: offsets 94.4 %,
existence 95.4 %, backscatter 75.7 %, transmittance 74.0 %. Glass still 43 mm off. B1 FAILED by 1,108 nats in the d
block right after the first existence step (iteration 10). Cause: after an existence step the E-pass S still held the
bound and gradients weighted by the old eps, so the d block started from a wrong baseline with stale gradients. Every
earlier run did the same each iteration (their B1 failures of 0.27 and 0.245 nats). S is now recomputed after any
existence step that moves eps.
History: smoke 11 (transmittances from the data) ended at the same local maximum (bound 60,574, B3 and B4 FAIL,
B1 FAIL by 0.245 at an existence step, glass 44.7 mm off). diag_glass.py refuted "the foreground positions drag the
glass": shifting all glass offsets together peaks at the truth with the fitted pf. The fitted state shows the cause
directly: the 32 glass elements' existence collapsed (median eps 2e-118, 91 % below 0.5) and 72 % kept their start
backscatter, log 0.2 against log 0.003. A glass that starts bright predicts echoes that never come, the first existence
step drops it, and at eps near 1e-118 its gradients vanish against the 1e-9 regularisation, so its backscatter can
never fall to where existing would win. Every other material: eps 0.9-1, backscatter moved. Changed: existence is held
for the first EPS_BURN = 10 iterations (skipping a step keeps the bound monotone), and a guard compares the table bound
with the last recorded bound before every existence step.
History: the long diagnostic (150 iterations allowed) stopped at iteration 70 on a local maximum, bound 60,690
against the truth start's 70,208: B3 FAIL (offsets 91.7 %, existence 92.7 %, lb 81.6 %), B4 FAIL (pf 0.069, pc
0.018), glass 44 mm off, every other material 0.7-3.1 mm. B1 FAILED by 0.27 nats: after iteration 69 the existence
step, rejected at all 13 halvings, reported 60,689.462 for the state a full pass had just scored 60,689.736. The same
comparison on the generator-2 fit agreed to 1e-8; a guard now logs any such mismatch. Since the elements' start
decides the basin (test above), the default start now takes offsets and transmittances from the events
(data_start) before the first iteration; the checks are unchanged. Checked against the truth before use: the
offsets from echo positions were worse than zero on the walls (median error 26.8 and 31.7 mm against 14.0 and 14.3),
because echo ranges carry the scale and offset (about 2.8 cm at 9 m), so offsets start at zero; the transmittances
were informative (glass 0.80 against 0.90, from 0.50) and are used.
History: the globals-start and elements-start tests answered the question their rule set. From the true elements B3
passed (offsets 98.3 % within 3 se, existence 97.4 %) and B4 nearly did (sigma 1.548 cm, 4.8 se high); from the true
globals both failed as from the default (offsets 51.9 %, sigma 2.65 cm). So the elements' start decides the basin,
and in every run the offset block was rejected at all halvings in most iterations: one step size shared by 2,172
elements fails whenever any element's crossings flip. The element blocks now accept per element (above).
History: the glass-start test refuted its hypothesis: glass started at the truth still ended 47 mm off (B4 sigma
2.86 cm), so glass is driven away by the fit, a symptom. Next test, rule written before running: CH23_START=globals
(range-error terms, sigma, pf, pc at the truth; elements and existence as usual) and CH23_START=elements (offsets,
backscatter, transmittance at the truth; globals and existence as usual). If one passes B3 and B4 and the other does
not, that one's initial values decide the basin; both failing points to existence or an interaction; both passing
means either suffices.
History: the ninth smoke run (block-own solves, compiled engine, 30 iterations in 4.2 min) failed B3 (d 89.9 %,
existence 90.4 %) and B4 (sigma 2.83 cm, pf 0.070, pc 0.021). Every material's median offset error was 0.8-3.9 mm
except glass: 50.0 mm, the 5 cm step cap, with transmittance still at its start 0.5 against 0.9. Cause test, rule
written before running: CH23_START=glass starts the glass elements (d, lb, lt) at the truth and the rest as usual.
Hypothesis "glass, stuck in a wrong basin, is what the globals absorb": supported if B4 passes and the final bound is
within 1,000 of the truth start's 70,208; refuted if B4 fails with sigma above 2 cm.
History: the truth-start cause test (8 iterations allowed, 3 run, reference engine) ended at bound 70,208 with B3
and B4 passing: by its rule the eighth run's failure is the start, not the model. But no element moved: the d and
lbt blocks were rejected at every halving in all three iterations. diag_block.py traced that to the step itself:
each block applied its components of the joint 3 x 3 Newton solve. After an existence step those projected steps were
rejected at all 8 halvings where the block's own solve was accepted (lbt, gain 10.5). mstep now solves each block's
own system. Its first hypothesis (projection not an ascent direction for over 10 % of elements) was refuted: 5 %.
History: the eighth smoke run (remembered steps, 26 iterations, 3.6 h on 22 processes) stopped on its convergence test.
B1 and B2 PASS; B3 FAIL (offsets within 3 se for 72 % of 576 elements, existence right for 90.7 % of 605); B4 FAIL
(sigma 2.87 cm against 1.5, pf 0.070 against 0.05, pc 0.022 against 0.010, offset 1.39 cm against 1.0). Its bound,
35,934, is about 34,000 below the bound at the truth (71,447 before the existence prior, about -1,505 for 2,172
elements). Cause test, rule written before running: CH23_START=truth runs the same fit from the true parameters
(existence 0.99/0.01) with CH23_ITERS=8. Hypothesis "the default start ends in a lower basin" is supported if that
run's final bound exceeds 35,934 by more than 1,000 and its B3 and B4 pass; it is refuted if its B4 fails with the
eighth run's signs (sigma above 2 cm or pf above 0.06), which would point to a mismatch between simulate() and the
likelihood. Anything else is reported as unexplained.
History: the seventh smoke run (three blocks) needed 6 halvings of the backscatter block in its first iteration, 11 min.
Changed: each block starts at twice its last accepted step. Stopped by hand after iteration 0; checks unchanged.
History: the sixth smoke run (element and global blocks) rejected the element step at all 8 halvings in iteration 10.
Moving d re-derives the crossings, so near element edges L jumps, and even 1/256 of a step flips crossings; backscatter
and transmittance, which do not change crossings, were held back with d. Changed: d is a block of its own with fewer
halvings. Stopped by hand at iteration 10; checks unchanged.
History: the fifth smoke run (one shared step for elements and globals) slowed to 15 min an iteration by iteration 10:
the joint step was rejected 12 times, so sigma, pf and pc stopped moving while the bound still rose through eps. One
bad element direction blocked every parameter. Changed: two blocks with their own halving (above). It was stopped
by hand at iteration 10; checks unchanged.
History: the fourth smoke run (one position at x = 2 m) stopped at the answerability gate: no wall, glass or hedge
element had 20 firings. Counts of well-observed elements per layout were computed (crossings only, no fit) and the
layout above chosen; no check changed.
History: the third smoke run (25 cm elements, 4 iterations) ran end to end with B1 and B2 passing, and failed B3 and
B4 for two reasons of design. Only 76 ground elements had 20 firings, so walls, glass and hedge were not tested, and
4 iterations do not converge (the bound was still rising by a third per iteration). Elements are now 50 cm and the
smoke run iterates like the full run. No check changed.
History: the second smoke run failed B2 (relative error 0.95) on the offsets of ground elements: the foreground
positions are spaced between the sensor and the first element, so they move with its offset, and the gradient
lacked that term. Added; 20 of 20 sampled parameters then agreed. The same run's Newton steps on log backscatter,
with almost no information in B, overflowed exp(); steps are now capped (above). Standard errors at the truth were
infinite for every element because an element with nothing behind it has no information on t and its 3 x 3 block is
singular; they are now taken from the block of parameters with information.
History: the first smoke run used every 4th channel and every 4th azimuth; no element was reached by 20 firings, and
the median of an empty set raised a warning before any fit. The smoke run was enlarged; no check changed.
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from scipy.special import expit, log_ndtr, logsumexp
from recon3d.runrec import RunRecord
import labs.ch22.firing_model as Z

HALV, HALV_D = 8, 4
EPS_BURN = 10                                          # iterations before existence is updated (History, run 12)                                    # halvings per block before the block keeps its old value
V, K, DELTA = 0.5, 4, 0.0015                          # element side (m), sub-rays, footprint half-angle (rad)
RMIN, RMAX = 0.5, 40.0
SP, S0, SD = Z.SP, 1e-4, 0.5                            # pulse sd (m), detection threshold and spread
NQ, BF, TF = 8, 0.05, 0.3                               # foreground positions, backscatter, transmittance
MMAX = 5                                                # elements per firing beyond which a firing is skipped (counted)
ELEV = np.radians(np.linspace(-52.1, 52.1, 64))
G = {}
START = os.environ.get("CH23_START", "default")     # "truth" starts the fit at the true parameters (cause test)
GEN = os.environ.get("CH23_GEN", "model")           # "helios": fit generator 2's events (helios_gen.py, CH23_EVENTS)
RELOCATE = int(os.environ.get("CH23_RELOCATE", "15"))  # every so many iterations; 0: never, as in the runs up to 17 Dec
FINE = int(os.environ.get("CH23_FINE", "0"))             # relocate's fine search every so many iterations; 0: never
JOINT = int(os.environ.get("CH23_JOINT", "0"))           # a joint step every so many iterations; 0: never (it gains nothing, see its docstring)
ENGINE = os.environ.get("CH23_ENGINE", "fast")       # "reference": the per-firing Python below; "fast": fast.py; "quick": quick.py


# ---------------------------------------------------------------- the scene
def plane(P0, e1, e2, n1, n2, **kw):
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float); n = np.cross(e1, e2)
    return dict(P0=np.asarray(P0, float), e1=e1, e2=e2, n=n / np.linalg.norm(n), n1=n1, n2=n2, **kw)


def scene(rng):
    c = lambda x: int(round(x / V))                                    # cells along a side of x metres
    P = [plane([0, 0, 0], [1, 0, 0], [0, 1, 0], c(20), c(20), beta=0.3, t=0.0, e=1.0, name="ground"),
         plane([15, 0, 0], [0, 0, 1], [0, 1, 0], c(5), c(20), beta=0.15, t=0.0, e=1.0, name="stone wall"),
         plane([14.75, 8, 1], [0, 0, 1], [0, 1, 0], c(2), c(4), beta=0.003, t=0.9, e=1.0, name="glass"),
         plane([18, 8, 0], [0, 0, 1], [0, 1, 0], c(4), c(4), beta=0.4, t=0.0, e=1.0, name="room wall"),
         plane([8.0, 2, 0], [0, 0, 1], [0, 1, 0], c(1.5), c(4), beta=0.3, t=0.5, e=1.0, name="hedge front"),
         plane([8.4, 2, 0], [0, 0, 1], [0, 1, 0], c(1.5), c(4), beta=0.3, t=0.5, e=1.0, name="hedge middle"),
         plane([8.8, 2, 0], [0, 0, 1], [0, 1, 0], c(1.5), c(4), beta=0.3, t=0.5, e=1.0, name="hedge back"),
         plane([12, 14, 0], [0, 0, 1], [0, 1, 0], c(1), c(1), beta=0.5, t=0.0, e=0.5, name="bin")]
    # the stone wall has a hole where the glass is: its elements there do not exist
    off = np.cumsum([0] + [p["n1"] * p["n2"] for p in P]); nE = int(off[-1])
    beta, t, e, pl = np.empty(nE), np.empty(nE), np.empty(nE), np.empty(nE, int)
    for i, p in enumerate(P):
        s = slice(off[i], off[i + 1]); beta[s], t[s], e[s], pl[s] = p["beta"], p["t"], p["e"], i
    w = P[1]; ii, jj = np.divmod(np.arange(w["n1"] * w["n2"]), w["n2"])
    hole = (ii * V >= 1.0) & (ii * V < 3.0) & (jj * V >= 8.0) & (jj * V < 12.0); e[off[1]:off[2]][hole] = 0.0
    beta = beta * np.exp(rng.normal(0, 0.2, nE))                          # material varies a little element to element
    z = rng.random(nE) < e                                               # existence drawn once for the walk
    d = rng.normal(0, 0.02, nE)                                          # true offsets from the plane, 2 cm spread
    return P, off, dict(d=d, lb=np.log(beta), lt=_logit(t), z=z, e=e), pl


def _logit(t):
    t = np.clip(t, 1e-6, 1 - 1e-6); return np.log(t / (1 - t))


def firings(smoke):
    pos = [np.array([6.0, y, 1.5]) for y in ((4.0, 10.0, 16.0) if smoke else range(2, 19, 2))]
    ch = np.arange(64); az = np.radians(np.arange(-90, 90, 0.6))           # the half circle facing the walls
    o, u = [], []
    for p in pos:
        el, a = np.meshgrid(ELEV[ch], az, indexing="ij"); el, a = el.ravel(), a.ravel()
        dirs = np.stack([np.cos(el) * np.cos(a), np.cos(el) * np.sin(a), np.sin(el)], 1)
        o.append(np.repeat(p[None], len(dirs), 0)); u.append(dirs)
    return np.concatenate(o), np.concatenate(u)


def subrays(u):
    a1 = np.cross(u, [0.0, 0.0, 1.0]); bad = np.linalg.norm(a1, axis=1) < 1e-6; a1[bad] = np.cross(u[bad], [1.0, 0, 0])
    a1 /= np.linalg.norm(a1, axis=1, keepdims=True); a2 = np.cross(u, a1)
    ph = 2 * np.pi * np.arange(K) / K
    U = u[:, None] + DELTA * (np.cos(ph)[None, :, None] * a1[:, None] + np.sin(ph)[None, :, None] * a2[:, None])
    return U / np.linalg.norm(U, axis=2, keepdims=True)                   # (F, K, 3)


def crossings(o, u, d):
    """Per firing: list of (element, sub-ray mask (K,), range per sub-ray (K,), dr/dd, cos incidence), for the
    elements whose cell a sub-ray hits with the element at its current offset d."""
    U = subrays(u); out = [dict() for _ in range(len(o))]
    for i, p in enumerate(G["P"]):
        n = p["n"]; den = U @ n                                          # (F, K)
        with np.errstate(divide="ignore", invalid="ignore"):
            s0 = (p["P0"] @ n - o @ n)[:, None] / den
        h0 = o[:, None] + s0[..., None] * U - p["P0"]
        a, b = np.floor(h0 @ p["e1"] / V).astype(np.int64), np.floor(h0 @ p["e2"] / V).astype(np.int64)
        ok = np.isfinite(s0) & (s0 > RMIN) & (s0 < RMAX) & (a >= 0) & (a < p["n1"]) & (b >= 0) & (b < p["n2"])
        f_, k_ = np.nonzero(ok)
        if not len(f_):
            continue
        j = G["off"][i] + a[f_, k_] * p["n2"] + b[f_, k_]
        s = s0[f_, k_] + d[j] / den[f_, k_]                              # the plane moved by d along n
        h = o[f_] + s[:, None] * U[f_, k_] - p["P0"] - d[j][:, None] * n
        inside = (np.floor(h @ p["e1"] / V) == a[f_, k_]) & (np.floor(h @ p["e2"] / V) == b[f_, k_]) & (s > RMIN)
        for f, k, jj, ss, dd, ins in zip(f_, k_, j, s, den[f_, k_], inside):
            if not ins:
                continue
            c = out[f].setdefault(int(jj), [np.zeros(K, bool), np.zeros(K), np.zeros(K)])
            c[0][k] = True; c[1][k] = ss; c[2][k] = 1.0 / dd
    res = []
    for f, c in enumerate(out):
        L = []
        for j, (m, s, inv) in c.items():
            L.append((j, m, s, float(np.mean(s[m])), float(np.mean(inv[m])), float(abs(u[f] @ G["P"][G["pl"][j]]["n"]))))
        res.append(sorted(L, key=lambda x: x[3]))
    return res


# ---------------------------------------------------------------- one firing: returns, echoes, event density
LU = -np.log(RMAX - RMIN)                                                # log density of a clutter range
FGR = None                                                               # filled per firing: foreground ranges


def ret_signals(cr, z, fg, th):
    """Returns in front-to-back order for existence pattern z and foreground node fg (None or range).
    Each: [range, lnS, cos, element or -1, dlnS (dict param -> derivative), dr (dict param -> derivative)]."""
    out = []
    a = np.full(K, 1.0 / K); fgT = 1.0
    if fg is not None:                                                   # fg = (range, dict of d range / d param)
        out.append([fg[0], np.log(BF) - 2 * np.log(fg[0]), 1.0, -1, {k_: -2.0 / fg[0] * v for k_, v in fg[1].items()}, dict(fg[1])]); fgT = TF * TF
    ex = [c for c, zz in zip(cr, z) if zz]
    for c in ex:
        j, m, s, r, drdd, cs = c
        T = np.full(K, fgT); dT = {}                                     # two-way transmittance per sub-ray
        for c2 in ex:
            if c2[0] == j:
                continue
            m2, s2 = c2[1], c2[2]; front = m & m2 & (s2 < s)
            if front.any():
                t2 = expit(th["lt"][c2[0]]); T = np.where(front, T * t2 * t2, T); dT[c2[0]] = (front, 2 * (1 - t2))
        wT = (a * m * T); tot = wT.sum()
        lnS = th["lb"][j] + np.log(cs) - 2 * np.log(r) + np.log(tot)
        dl = {("lb", j): 1.0, ("d", j): -2.0 / r * drdd}
        for i, (front, g) in dT.items():
            dl[("lt", i)] = g * wT[front].sum() / tot
        out.append([r, lnS, cs, j, dl, {("d", j): drdd}])
    return out


def peaks_with_grad(R, H, dR, dH):
    """Echo peaks of detected pulses at ranges R with heights H (= signals); dR, dH: lists of dicts of derivatives.
    Returns list of (peak, index of the nearest pulse, derivative dict)."""
    o = np.argsort(R); R = np.asarray(R)[o]
    if len(R) == 1 or np.all(np.diff(R) > 8 * SP):                      # isolated pulses: each peak is its pulse
        return [(float(R[k]), k, dict(dR[i])) for k, i in enumerate(o)], o
    H = np.asarray(H)[o]; dR = [dR[i] for i in o]; dH = [dH[i] for i in o]
    pk = Z.echoes(R, H); out = []
    for p in pk:
        g = np.nonzero(np.abs(R - p) < 8 * SP)[0]
        if len(g) == 1 and abs(R[g[0]] - p) < 1e-12:
            out.append((float(p), g[0], dict(dR[g[0]]))); continue
        e = np.exp(-(p - R[g]) ** 2 / (2 * SP * SP)); Fp = (H[g] * e * ((R[g] - p) ** 2 / SP ** 2 - 1)).sum()
        d = {}
        for gi, ei in zip(g, e):
            fr = H[gi] * ei * (1 - (R[gi] - p) ** 2 / SP ** 2); fh = ei * (R[gi] - p) * H[gi]   # dF/dr, dF/dlnh
            for k_, v in dR[gi].items():
                d[k_] = d.get(k_, 0.0) - fr * v / Fp
            for k_, v in dH[gi].items():
                d[k_] = d.get(k_, 0.0) - fh * v / Fp
        out.append((float(p), int(g[np.argmin(np.abs(R[g] - p))]), d))
    return out, o


def mean_range(p, cs, th):
    return p * (1 + th["kap"]) + th["off"] + th["cinc"] * (1 / cs - 1)


def gauss_term(rho, p, cs, dp, th, grad, acc):
    """log N(rho; mu(p), sig) and its derivatives; adds (x, y) to the WLS accumulator."""
    mu = mean_range(p, cs, th); r_ = rho - mu; s2 = th["sig"] ** 2
    v = -0.5 * np.log(2 * np.pi * s2) - 0.5 * r_ * r_ / s2
    if grad is not None:
        f = r_ / s2
        for k_, dv in dp.items():
            grad[k_] = grad.get(k_, 0.0) + f * (1 + th["kap"]) * dv
        grad["kap"] = grad.get("kap", 0.0) + f * p; grad["off"] = grad.get("off", 0.0) + f; grad["cinc"] = grad.get("cinc", 0.0) + f * (1 / cs - 1)
    acc.append((p, 1.0 / cs - 1, rho - p))
    return v


def event_terms(obs, P, th, want_grad):
    """All clutter cases for the peaks P (list of (p, cos, dp)). Yields (log density, grad dict, clutter flag, WLS rows)."""
    c, r1, r2 = obs; pc = th["pc"]; L = RMAX - RMIN; m = len(P); out = []

    def T(items, cl, extra=0.0, dextra=None):
        g = dict(dextra or {}) if want_grad else None; acc = []; v = (np.log(pc) if cl else np.log1p(-pc)) + extra
        for rho, (p, cs, dp) in items:
            v += gauss_term(rho, p, cs, dp, th, g, acc)
        out.append((v, g, cl, acc))
    if m == 0:
        if c == 0:
            T([], False)
        elif c == 1:
            T([], True, LU)
    elif m == 1:
        if c == 1:
            T([(r1, P[0])], False)
        elif c == 2:
            if r2 > P[0][0]:
                T([(r1, P[0])], True, LU)
            if r1 < P[0][0]:
                T([(r2, P[0])], True, LU)
    else:
        if c == 2:
            T([(r1, P[0]), (r2, P[-1])], False)
            gap = P[-1][0] - P[0][0]; dg = {}
            for k_ in set(P[0][2]) | set(P[-1][2]):
                dg[k_] = (P[-1][2].get(k_, 0.0) - P[0][2].get(k_, 0.0)) / gap
            T([(r1, P[0]), (r2, P[-1])], True, np.log(gap / L), dg)
            if r1 < P[0][0]:
                T([(r2, P[-1])], True, LU)
            if r2 > P[-1][0]:
                T([(r1, P[0])], True, LU)
    return out


def firing(cr, obs, th, want_grad):
    """Exact sum over foreground, detections and clutter for every existence pattern z of the firing's elements.
    Returns logp[z], and per z: (grad dict of the complete-data log-likelihood averaged over the posterior,
    E[foreground], E[clutter], WLS rows with weights)."""
    m = len(cr); near = cr[0][3] if m else RMAX
    fr = (np.arange(NQ) + 0.5) / NQ                                      # foreground positions move with the first element
    fgs = [None] + [(RMIN + q * (near - RMIN), {("d", cr[0][0]): q * cr[0][4]} if m else {}) for q in fr]
    lpf = [np.log1p(-th["pf"])] + [np.log(th["pf"] / NQ)] * NQ
    zs = list(product((0, 1), repeat=m)); logp = np.empty(len(zs)); per = []
    for zi, z in enumerate(zs):
        terms = []                                                       # (log weight, grad, fg flag, clutter flag, rows)
        for fg, lf in zip(fgs, lpf):
            rs = ret_signals(cr, z, fg, th); R = len(rs)
            lnS = np.array([x[1] for x in rs]); zeta = (lnS - np.log(S0)) / SD
            l1, l0 = log_ndtr(zeta), log_ndtr(-zeta)
            for D in product((0, 1), repeat=R):
                D = np.array(D, bool); lD = l1[D].sum() + l0[~D].sum()
                idx = np.nonzero(D)[0]
                if len(idx):
                    pk, o = peaks_with_grad([rs[i][0] for i in idx], [np.exp(rs[i][1]) for i in idx],
                                            [rs[i][5] for i in idx], [rs[i][4] for i in idx])
                    P = [(p, rs[idx[o[g]]][2], dp) for p, g, dp in pk]
                else:
                    P = []
                ev = event_terms(obs, P, th, want_grad)
                if want_grad and ev:
                    gD = {}                                              # detection terms, once per subset
                    for i in range(R):
                        f = np.exp(-0.5 * zeta[i] ** 2 - 0.5 * np.log(2 * np.pi) - (l1[i] if D[i] else l0[i])) * (1 if D[i] else -1) / SD
                        for k_, dv in rs[i][4].items():
                            gD[k_] = gD.get(k_, 0.0) + f * dv
                for v, g, cl, acc in ev:
                    if want_grad:
                        for k_, dv in gD.items():
                            g[k_] = g.get(k_, 0.0) + dv
                    terms.append((lf + lD + v, g, fg is not None, cl, acc))
        if not terms:
            logp[zi] = -np.inf; per.append(None); continue
        lw = np.array([t[0] for t in terms]); logp[zi] = logsumexp(lw); w = np.exp(lw - logp[zi])
        if want_grad:
            G_ = {}
            for wi, t in zip(w, terms):
                if wi < 1e-300:
                    continue
                for k_, v in t[1].items():
                    G_[k_] = G_.get(k_, 0.0) + wi * v
            rows = [(wi, a) for wi, t in zip(w, terms) for a in t[4] if wi > 1e-300]
            per.append((G_, float(sum(wi for wi, t in zip(w, terms) if t[2])), float(sum(wi for wi, t in zip(w, terms) if t[3])), rows))
        else:
            per.append(None)
    return np.array(zs, bool).reshape(len(zs), m), logp, per


# ---------------------------------------------------------------- generator 1: the model's own likelihood
def simulate(o, u, th, z, rng):
    cr = crossings(o, u, th["d"]); obs = []
    for f, c in enumerate(cr):
        c = c[:MMAX]; zz = [bool(z[x[0]]) for x in c]; near = c[0][3] if c else RMAX
        fg = (RMIN + (rng.integers(NQ) + 0.5) / NQ * (near - RMIN), {}) if rng.random() < th["pf"] else None
        rs = ret_signals(c, zz, fg, th); det = [x for x in rs if rng.random() < np.exp(log_ndtr((x[1] - np.log(S0)) / SD))]
        pk = Z.echoes([x[0] for x in det], [np.exp(x[1]) for x in det]) if det else np.empty(0)
        cs = [det[int(np.argmin([abs(x[0] - p) for x in det]))][2] for p in pk]
        rep = [mean_range(p, q, th) + rng.normal(0, th["sig"]) for p, q in zip(pk, cs)]
        if rng.random() < th["pc"]:
            rep.append(rng.uniform(RMIN, RMAX) + rng.normal(0, th["sig"]))
        rep = sorted(rep)
        obs.append((0, 0.0, 0.0) if not rep else (1, rep[0], 0.0) if len(rep) == 1 else (2, rep[0], rep[-1]))
    return obs


# ---------------------------------------------------------------- E-pass over all firings, in parallel
def _init(P, off, pl, o, u, obs):
    G.update(P=P, off=off, pl=pl, o=o, u=u, obs=obs)


def _chunk(args):
    a, b, th, eps, want = args
    if ENGINE != "reference":
        from labs.ch23 import fast
        return fast.chunk(a, b, th, eps, want, G, crossings)
    cr = crossings(G["o"][a:b], G["u"][a:b], th["d"]); nE = len(th["d"])
    out = dict(L=0.0, skipped=0, tables=[], g=np.zeros((nE, 3)), B=np.zeros((nE, 3, 3)), gg=np.zeros(3), Bg=np.zeros((3, 3)),
               fg=0.0, cl=0.0, n=0, X=np.zeros((3, 3)), Xy=np.zeros(3), yy=0.0, sw=0.0, reach=np.zeros(nE, np.int64),
               Lf=np.zeros(len(cr)), cnt=np.array([len(c) for c in cr], np.int64), jsf=np.array([x[0] for c in cr for x in c], np.int64))
    col = {"d": 0, "lb": 1, "lt": 2}; gcol = {"kap": 0, "off": 1, "cinc": 2}
    for f, c in enumerate(cr):
        if len(c) > MMAX:
            out["skipped"] += 1; continue
        js = np.array([x[0] for x in c], np.int64); out["reach"][js] += 1
        zs, logp, per = firing(c, G["obs"][a + f], th, want)
        q = np.prod(np.where(zs, eps[js], 1 - eps[js]), axis=1) if len(js) else np.ones(1)
        ok = q > 0; out["Lf"][f] = float((q[ok] * logp[ok]).sum()); out["L"] += out["Lf"][f]; out["tables"].append((js, logp)); out["n"] += 1
        if not want:
            continue
        gf = {}
        for qi, pz in zip(q, per):
            if pz is None or qi == 0:
                continue
            for k_, v in pz[0].items():
                gf[k_] = gf.get(k_, 0.0) + qi * v
            out["fg"] += qi * pz[1]; out["cl"] += qi * pz[2]
            for w, (p, x2, y) in pz[3]:
                x = np.array([p, 1.0, x2]); out["X"] += qi * w * np.outer(x, x); out["Xy"] += qi * w * x * y; out["yy"] += qi * w * y * y; out["sw"] += qi * w
        ge = {}
        for k_, v in gf.items():
            if isinstance(k_, tuple):
                ge.setdefault(k_[1], np.zeros(3))[col[k_[0]]] += v
            else:
                out["gg"][gcol[k_]] += v
        for j, v in ge.items():
            out["g"][j] += v; out["B"][j] += np.outer(v, v)
        gv = np.array([gf.get(k_, 0.0) for k_ in gcol]); out["Bg"] += np.outer(gv, gv)
    return out


def _chunk_sub(args):
    a, b, th, eps, sel, fsel = args
    from labs.ch23 import fast
    return fast.chunk(a, b, th, eps, False, G, crossings, sel, fsel)


def epass_sub(pool, th, eps, sel, fsel, nchunk):
    """Per-firing bound terms only where a firing touches an element in sel now or a firing in fsel (NaN elsewhere),
    incidence everywhere. Compiled engines only."""
    if ENGINE == "quick":
        return _quick().epass_sub(_threads(), th, eps, sel, fsel, nchunk)
    n = len(G["obs"]); cuts = np.linspace(0, n, nchunk + 1).astype(int)
    R = list(pool.map(_chunk_sub, [(a, b, th, eps, sel, fsel) for a, b in zip(cuts[:-1], cuts[1:])]))
    return {k: np.concatenate([r[k] for r in R]) for k in ("Lf", "cnt", "jsf")}


def _quick():
    from labs.ch23 import quick
    if quick.B.G is not G:                                               # run as a script, batch.py is a second module object
        quick.B.G.update(G)
    return quick


def _threads(_p=[]):
    if not _p:
        from concurrent.futures import ThreadPoolExecutor
        _p.append(ThreadPoolExecutor(int(os.environ.get("WORKERS", "8"))))
    return _p[0]


def epass(pool, th, eps, want, nchunk):
    if ENGINE == "quick":
        return _quick().epass(_threads(), th, eps, want, nchunk)
    n = len(G["obs"]); cuts = np.linspace(0, n, nchunk + 1).astype(int)
    R = list(pool.map(_chunk, [(a, b, th, eps, want) for a, b in zip(cuts[:-1], cuts[1:])]))
    cat = ("Lf", "cnt", "jsf")                                            # per firing, in firing order
    out = {k: (np.concatenate([r[k] for r in R]) if k in cat else [t for r in R for t in r["tables"]] if k == "tables" else sum(r[k] for r in R)) for k in R[0]}
    return out


def prior_entropy(eps):
    e = np.clip(eps, 1e-300, 1 - 1e-16)
    return float((np.log(0.5) - e * np.log(e) - (1 - e) * np.log1p(-e)).sum())


def bound_from_tables(tables, eps):
    L = 0.0
    for js, logp in tables:
        if len(js):
            zs = np.array(list(product((0, 1), repeat=len(js))), bool); q = np.prod(np.where(zs, eps[js], 1 - eps[js]), axis=1)
        else:
            q = np.ones(1)
        ok = q > 0; L += float((q[ok] * logp[ok]).sum())
    return L + prior_entropy(eps)


def eps_step(tables, eps, active):
    """Coordinate ascent on every eps_j at once from the stored tables; halved in logit space until L does not fall."""
    A = np.zeros(len(eps))
    for js, logp in tables:
        if not len(js):
            continue
        zs = np.array(list(product((0, 1), repeat=len(js))), bool); q = np.where(zs, eps[js], 1 - eps[js])
        for k, j in enumerate(js):
            qo = np.prod(np.delete(q, k, axis=1), axis=1)
            A[j] += (qo[zs[:, k]] * logp[zs[:, k]]).sum() - (qo[~zs[:, k]] * logp[~zs[:, k]]).sum()
    L0 = bound_from_tables(tables, eps); lo = _logit(eps); tgt = np.where(active, np.clip(A, -700, 700), lo)
    for h in range(13):
        new = expit(lo + (tgt - lo) / 2 ** h); L1 = bound_from_tables(tables, new)
        if L1 >= L0:
            return new, L1, h
    return eps, L0, 13


def se_informative(Bj):
    """Standard errors from an information matrix, summing only over its eigen-directions with eigenvalue above 1e-12
    of the largest. Equal to sqrt(diag(inv(Bj))) when Bj is well conditioned; a parameter that lies only in
    uninformative directions gets se = inf instead of a negative or meaningless variance."""
    lam, V = np.linalg.eigh(Bj); ok = lam > 1e-12 * max(lam.max(), 1e-300)
    v = (V[:, ok] ** 2 / lam[ok]).sum(1)
    return np.where((v > 0) & (np.abs(V[:, ~ok]).sum(1) < 1e-6) if (~ok).any() else v > 0, np.sqrt(np.maximum(v, 0)), np.inf)


def data_start(o, u, obs, nE):
    """Element offsets and transmittances from the events, before any fit. d: median over the element's firings of
    (echo range - crossing range at d = 0) x (u . n), for echoes within 0.15 m of the crossing; t: sqrt of the share of
    firings that cross it and report an echo more than 0.3 m beyond it, where any firing does (else t = 0.5)."""
    cr = crossings(o, u, np.zeros(nE)); dd = [[] for _ in range(nE)]; npass = np.zeros(nE); nbeh = np.zeros(nE)
    for c, (k, r1, r2) in zip(cr, obs):
        rs = [x for x in ((r1, r2) if k == 2 else (r1,) if k == 1 else ())]
        for j, m, s_, r, inv, cs in c:
            for e in rs:
                if abs(e - r) < 0.15:
                    dd[j].append((e - r) / inv)                         # inv = 1 / (u . n): d = (range change) (u . n)
            npass[j] += 1; nbeh[j] += any(e > r + 0.3 for e in rs)
    d = np.array([np.clip(np.median(x), -0.05, 0.05) if len(x) else 0.0 for x in dd])
    share = np.where(npass > 0, nbeh / np.maximum(npass, 1), np.nan)
    t = np.where(np.isfinite(share) & (nbeh > 0), np.sqrt(np.clip(share, 0.01, 0.99)), 0.5)
    return d, _logit(t)


def _pairs(S):
    """(element, firing) pairs of an E-pass."""
    return S["jsf"], np.repeat(np.arange(len(S["cnt"])), S["cnt"])


def _merge(Sa, Sb, take):
    """Per-firing state with the firings in `take` from Sb and the rest from Sa (Lf and incidence only)."""
    ja, fa = _pairs(Sa); jb, fb = _pairs(Sb)
    ka, kb = ~take[fa], take[fb]
    f = np.concatenate([fa[ka], fb[kb]]); j = np.concatenate([ja[ka], jb[kb]]); o = np.argsort(f, kind="stable")
    return dict(Lf=np.where(take, Sb["Lf"], Sa["Lf"]), cnt=np.bincount(f, minlength=len(take)), jsf=j[o])


def colours(j, f, nE):
    """Greedy colouring of elements so that no two of one colour share a firing (largest degree first)."""
    from scipy.sparse import coo_matrix
    A = coo_matrix((np.ones(len(j)), (j, f)), shape=(nE, int(f.max()) + 1 if len(f) else 1)).tocsr()
    C = (A @ A.T).tocsr(); col = np.full(nE, -1); deg = np.diff(C.indptr)
    for e in np.argsort(-deg, kind="stable"):
        used = set(col[C.indices[C.indptr[e]:C.indptr[e + 1]]].tolist())
        c = 0
        while c in used:
            c += 1
        col[e] = c
    return col


def element_block(pool, th, eps, S, part, nh, nch):
    """Block-coordinate ascent for "d" or "lbt" with acceptance per element. The full proposal is the block's own BHHH
    step (capped as in mstep). Elements are moved one colour at a time; in each round every pending element whose firings
    (before or after the move) no other pending element touches is accepted if the bound summed over those firings does
    not fall, else its step is halved (at most nh times). The full bound is recomputed after the block; if it fell (it
    cannot, up to rounding) the block keeps its old values. Returns th, S (with gradients), L, accepted share."""
    if ENGINE == "quick":                                                 # the same rule with lists made once (quick.py)
        cur, _, acc, moving = _quick().block(_threads(), th, eps, S, mstep(th, S, 1.0, part), nh)
        S3 = epass(pool, cur, eps, "lean", nch); L3 = S3["L"] + prior_entropy(eps); L0 = S["L"] + prior_entropy(eps)
        return (cur, S3, L3, float(acc[moving].mean()) if moving.any() else 0.0) if L3 >= L0 else (th, S, L0, 0.0)
    keys = ("d",) if part == "d" else ("lb", "lt"); nE = len(th["d"])
    prop = mstep(th, S, 1.0, part); delta = {k: prop[k] - th[k] for k in keys}
    moving = np.zeros(nE, bool)
    for k in keys:
        moving |= delta[k] != 0
    j0, f0 = _pairs(S)
    if part == "d":
        Sp = epass(pool, prop, eps, False, nch); jp, fp = _pairs(Sp); j0, f0 = np.concatenate([j0, jp]), np.concatenate([f0, fp])
    col = colours(j0, f0, nE)
    cur = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in th.items()}; Sc = S; L0 = S["L"] + prior_entropy(eps)
    acc = np.zeros(nE, bool)
    for c in range(int(col.max()) + 1 if nE else 0):
        pend = moving & (col == c)
        for h in range(nh + 1):
            if not pend.any():
                break
            cand = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cur.items()}
            for k in keys:
                cand[k][pend] = cur[k][pend] + delta[k][pend] / 2 ** h
            ja, fa = _pairs(Sc)
            if ENGINE != "reference":                                    # only firings a pending element touches
                fsel = np.zeros(len(Sc["Lf"]), bool); fsel[fa[pend[ja]]] = True
                S2 = epass_sub(pool, cand, eps, pend, fsel, nch)
            else:
                S2 = epass(pool, cand, eps, False, nch)
            jb, fb = _pairs(S2)
            jj = np.concatenate([ja, jb]); ff = np.concatenate([fa, fb]); m = pend[jj]
            jf = np.unique(np.stack([jj[m], ff[m]], 1), axis=0)                    # (element, firing) for pending
            shared = np.bincount(jf[:, 1], minlength=len(S2["Lf"])) > 1             # firing touched by 2 pending
            clash = np.zeros(nE, bool); np.logical_or.at(clash, jf[:, 0], shared[jf[:, 1]])
            dL = np.zeros(nE); np.add.at(dL, jf[:, 0], S2["Lf"][jf[:, 1]] - Sc["Lf"][jf[:, 1]])
            ok = pend & ~clash & (dL >= 0)
            if ok.any():                                                 # the accepted elements' firings are
                for k in keys:                                           # touched by no other moved element, so
                    cur[k][ok] = cand[k][ok]                             # the round's own pass holds their new values
                acc |= ok; pend &= ~ok
                tf = np.zeros(len(S2["Lf"]), bool); tf[jf[ok[jf[:, 0]], 1]] = True
                Sc = _merge(Sc, S2, tf)
    S3 = epass(pool, cur, eps, True, nch); L3 = S3["L"] + prior_entropy(eps)
    if L3 < L0:
        return th, S, L0, 0.0
    return cur, S3, L3, float(acc[moving].mean()) if moving.any() else 0.0


D_GRID = np.arange(-0.10, 0.1001, 0.01)                                   # m; the start is 0 and the step cap 5 cm
LB_GRID = np.log([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
T_GRID = np.array([1e-3, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99])


FINE_D = (np.arange(-20, 21) * 1e-3, np.arange(-9, 10) * 1e-4)             # m, around the present offset, then around the best of them
FINE_LB, FINE_LT = (0.0, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6), (0.0, -0.8, -0.3, 0.3, 0.8)


def relocate(pool, th, eps, S, nch, fine=False):
    """Search beyond the reach of small steps, from the data alone. Every element reached by a firing tries, as existing
    (eps 1 - 1e-6), all offsets of D_GRID with its own backscatter and three fixed ones, then all pairs of LB_GRID and
    T_GRID at its best offset. A proposal is taken only if the exact bound over the element's firings, with the prior and
    entropy of its existence, rises. One colour of elements at a time, as in element_block, so that each change is exact.
    fine: the search near the present place instead, for a bound with jumps: offsets within 20 mm every 1 mm, then every
    0.1 mm around the best, then small changes of backscatter and transmittance there. Existence keeps its value.
    Returns th, eps, S (with gradients), the bound and the number of elements moved."""
    if ENGINE == "quick":
        cur, e, _, acc = _quick().search(_threads(), th, eps, S, fine); S3 = epass(pool, cur, e, True, nch); L0, L3 = S["L"] + prior_entropy(eps), S3["L"] + prior_entropy(e)
        return (cur, e, S3, L3, int(acc.sum())) if L3 >= L0 else (th, eps, S, L0, 0)
    nE = len(th["d"]); cur = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in th.items()}; e = eps.copy(); L0 = S["L"] + prior_entropy(eps)
    H = lambda q: np.log(0.5) - np.clip(q, 1e-300, 1) * np.log(np.clip(q, 1e-300, 1)) - (1 - q) * np.log(np.maximum(1 - q, 1e-300))
    at = [_pairs(S)] + [_pairs(epass(pool, dict(cur, d=s), e, False, nch)) for s in ((cur["d"] - 0.02, cur["d"], cur["d"] + 0.02) if fine else (np.full(nE, -0.1), np.zeros(nE), np.full(nE, 0.1)))]      # everywhere it may go
    j, f = (np.concatenate(x) for x in zip(*at)); col = colours(j, f, nE)
    Sc, moved = S, np.zeros(nE, bool); alive = np.zeros(nE, bool); alive[j] = True      # also those that no firing reaches where they are now

    def trial(pend, d, lb, lt, ex):
        c = dict(cur, d=np.where(pend, d, cur["d"]), lb=np.where(pend, lb, cur["lb"]), lt=np.where(pend, lt, cur["lt"])); q = np.where(pend, ex, e)
        ja, fa = _pairs(Sc); fsel = np.zeros(len(Sc["Lf"]), bool); fsel[fa[pend[ja]]] = True
        S2 = epass_sub(pool, c, q, pend, fsel, nch); jb, fb = _pairs(S2); jj, ff = np.concatenate([ja, jb]), np.concatenate([fa, fb]); m = pend[jj]
        jf = np.unique(np.stack([jj[m], ff[m]], 1), axis=0); shared = np.bincount(jf[:, 1], minlength=len(S2["Lf"])) > 1
        clash = np.zeros(nE, bool); np.logical_or.at(clash, jf[:, 0], shared[jf[:, 1]])
        gain = np.zeros(nE); np.add.at(gain, jf[:, 0], S2["Lf"][jf[:, 1]] - Sc["Lf"][jf[:, 1]]); gain += np.where(pend, H(q) - H(e), 0.0)
        return np.where(pend & ~clash, gain, -np.inf), S2, jf

    for c in range(int(col.max()) + 1):
        pend = alive & (col == c)
        if not pend.any():
            continue
        best = np.full(nE, 1e-6); D, B, T = cur["d"].copy(), cur["lb"].copy(), cur["lt"].copy(); X = e.copy()
        def keep(gain, d, lb, lt, ex):
            w = gain > best; best[w] = gain[w]
            for a, v in ((D, d), (B, lb), (T, lt), (X, ex)):
                a[w] = np.broadcast_to(v, nE)[w]
        one = 1 - 1e-6
        for g in FINE_D if fine else ():
            at = D.copy()
            for x in g:
                keep(trial(pend, at + x, cur["lb"], cur["lt"], e)[0], at + x, cur["lb"], cur["lt"], e)
        at = D.copy()
        for x, y in product(FINE_LB, FINE_LT) if fine else ():
            keep(trial(pend, at, cur["lb"] + x, cur["lt"] + y, e)[0], at, cur["lb"] + x, cur["lt"] + y, e)
        for d in () if fine else D_GRID:
            for lb in (cur["lb"], np.log(0.3), np.log(0.05), np.log(0.003)):
                keep(trial(pend, d, lb, cur["lt"], one)[0], d, lb, cur["lt"], one)
        at = D.copy()
        for lb in () if fine else LB_GRID:
            for tt in T_GRID:
                keep(trial(pend, at, lb, _logit(tt), one)[0], at, lb, _logit(tt), one)
        go = pend & (best > 1e-6)
        if not go.any():
            continue
        gain, S2, jf = trial(go, D, B, T, X); ok = go & (gain > 0)                    # all winners of the colour together
        for a, k in ((D, "d"), (B, "lb"), (T, "lt")):
            cur[k] = np.where(ok, a, cur[k])
        e = np.where(ok, X, e); moved |= ok; tf = np.zeros(len(S2["Lf"]), bool); tf[jf[ok[jf[:, 0]], 1]] = True; Sc = _merge(Sc, S2, tf)
    S3 = epass(pool, cur, e, True, nch); L3 = S3["L"] + prior_entropy(e)
    return (cur, e, S3, L3, int(moved.sum())) if L3 >= L0 else (th, eps, S, L0, 0)


def _grads(args):
    """Gradient of the bound's own term per firing, as (firing, parameter, value) triples; parameters 3 j + (d, lb, lt), then kap, off, cinc."""
    a, b, th, eps = args; nE = len(th["d"]); col = {"d": 0, "lb": 1, "lt": 2, "kap": 0, "off": 1, "cinc": 2}; F, K, V_ = [], [], []
    for f, c in enumerate(crossings(G["o"][a:b], G["u"][a:b], th["d"])):
        if len(c) > MMAX:
            continue
        js = np.array([x[0] for x in c], np.int64); zs, _, per = firing(c, G["obs"][a + f], th, True); q = np.prod(np.where(zs, eps[js], 1 - eps[js]), axis=1) if len(js) else np.ones(1); g = {}
        for qi, pz in zip(q, per):
            if pz is not None and qi > 1e-12:
                for k, v in pz[0].items():
                    i = 3 * k[1] + col[k[0]] if isinstance(k, tuple) else 3 * nE + col[k]; g[i] = g.get(i, 0.0) + qi * v
        F += [a + f] * len(g); K += list(g); V_ += list(g.values())
    return np.array(F, np.int64), np.array(K, np.int64), np.array(V_)


def joint_step(pool, th, eps, S, nch, lam):
    """One damped step for the backscatters and transmittances of all elements together. The outer-product matrix of the per-firing gradients
    holds how they trade against each other (the layers of a hedge share the light), which the element blocks ignore. The first version moved
    the offsets and range-error terms as well and was rejected at all 8 dampings: somewhere among 2,000 moved offsets a sub-ray always changes
    its cell and the bound jumps. Brightness and transmittance move no crossing. The second version was rejected
    too: a fixed floor of 1e-6 let elements without information jump a full unit at any damping. The floor now grows with the damping, and the step gains
    0.00002 in the bound: the element blocks had already reached a maximum in these parameters. The idea that the fit creeps along a ridge between
    the hedge's layers is refuted; what is left are separate maxima. Taken only if the exact bound rises, else the damping grows. Returns th, S, bound, damping, damping tries used."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu
    nE = len(th["d"]); n = len(G["obs"]); cuts = np.linspace(0, n, nch + 1).astype(int); L0 = S["L"] + prior_entropy(eps)
    F, K, V_ = (np.concatenate(x) for x in zip(*pool.map(_grads, [(a, b, th, eps) for a, b in zip(cuts[:-1], cuts[1:])])))
    keep = (K < 3 * nE) & (K % 3 != 0); F, K, V_ = F[keep], K[keep], V_[keep]        # backscatter and transmittance only (docstring)
    J = coo_matrix((V_, (F, K)), shape=(n, 3 * nE + 3)).tocsr(); g = np.asarray(J.sum(0)).ravel(); H = (J.T @ J).tocsc(); D = H.diagonal()
    for h in range(8):
        x = splu((H + diags(lam * (D + 0.1) + 1e-9)).tocsc()).solve(g); e = x[:3 * nE].reshape(-1, 3); c = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in th.items()}
        for i, (k, cap) in enumerate((("d", 0.02), ("lb", 1.0), ("lt", 1.0))):
            c[k] = th[k] + np.clip(e[:, i], -cap, cap)
        for i, k in enumerate(("kap", "off", "cinc")):
            c[k] = th[k] + float(x[3 * nE + i])
        S2 = epass(pool, c, eps, True, nch); L2 = S2["L"] + prior_entropy(eps)
        if L2 > L0:
            return c, S2, L2, max(lam / 5, 1e-4), h
        lam = max(lam, 1e-3) * 6
    return th, S, L0, lam, 8


def spent(S, sig):
    """Residuals used up by fitted parameters: min(1, echo weight) per element offset, and the three range-error terms."""
    return float(np.minimum(S["B"][:, 0, 0] * sig ** 2, 1).sum()) + 3


def mstep(th, S, step, part):
    """Proposed parameters for one block: part "d" or "lbt" (Newton with the outer-product Hessian per element, on the offsets or on log backscatter and logit transmittance) or part
    "globals" (WLS for range error, closed forms for sigma, pf, pc)."""
    new = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in th.items()}
    if part == "globals":
        return _globals(th, S, step, new)
    keys = ("d",) if part == "d" else ("lb", "lt")                       # part "d" moves planes and re-derives crossings
    idx = [("d", "lb", "lt").index(k) for k in keys]                     # the block's own system, not a projection
    Bb = S["B"][:, idx][:, :, idx] + 1e-9 * np.eye(len(idx))             # of the joint 3 x 3 step (diag_block.py)
    dx = np.linalg.solve(Bb, S["g"][:, idx][..., None])[..., 0]          # BHHH: H ~ -sum g g^T
    seen = S["B"][:, 0, 0] + S["B"][:, 1, 1] + S["B"][:, 2, 2] > 0
    for c, k in enumerate(keys):
        new[k] = th[k] + step * np.where(seen, dx[:, c], 0.0)
    for k, cap in (("d", 0.05), ("lb", 1.0), ("lt", 2.0)):                # never jump more than 5 cm, e, e^2 in one step
        new[k] = th[k] + np.clip(new[k] - th[k], -cap, cap)
    return new


def _globals(th, S, step, new):
    if S["sw"] > 0:
        beta = np.linalg.solve(S["X"] + 1e-12 * np.eye(3), S["Xy"]); full = dict(kap=beta[0], off=beta[1], cinc=beta[2])
        for k in full:
            new[k] = th[k] + step * (full[k] - th[k])
        b = np.array([new["kap"], new["off"], new["cinc"]]); rss = S["yy"] - 2 * b @ S["Xy"] + b @ S["X"] @ b
        new["sig"] = th["sig"] + step * (np.sqrt(max(rss / S["sw"], 1e-12)) - th["sig"])
    new["pf"] = th["pf"] + step * (min(max(S["fg"] / S["n"], 1e-9), 1 - 1e-9) - th["pf"])
    new["pc"] = th["pc"] + step * (min(max(S["cl"] / S["n"], 1e-9), 1 - 1e-9) - th["pc"])
    return new


def _subset(args):
    idx, th, eps = args
    if ENGINE == "quick":
        return _quick().subset(idx, th, eps)
    cr = crossings(G["o"][idx], G["u"][idx], th["d"]); L = 0.0
    for f, c in zip(idx, cr):
        if len(c) > MMAX:
            continue
        js = np.array([x[0] for x in c], np.int64); zs, logp, _ = firing(c, G["obs"][f], th, False)
        q = np.prod(np.where(zs, eps[js], 1 - eps[js]), axis=1) if len(js) else np.ones(1); ok = q > 0; L += float((q[ok] * logp[ok]).sum())
    return L


def grad_check(pool, th, eps, S, rng, n):
    """Central differences of L against the analytic gradient for n random parameters of reached elements."""
    cr = crossings(G["o"], G["u"], th["d"]); who = {}
    for f, c in enumerate(cr):
        if len(c) <= MMAX:
            for x in c:
                who.setdefault(x[0], []).append(f)
    cand = [j for j, fs in who.items() if eps[j] > 0.5 and len(fs) >= 5]; rows = []; h = 1e-6
    jobs = []
    for _ in range(n):
        j = int(rng.choice(cand)); k = ["d", "lb", "lt"][int(rng.integers(3))]; idx = np.array(who[j])
        for sgn in (1, -1):
            t2 = {kk: (v.copy() if isinstance(v, np.ndarray) else v) for kk, v in th.items()}; t2[k][j] += sgn * h; jobs.append((idx, t2, eps))
        rows.append(dict(element=j, param=k, analytic=float(S["g"][j, ["d", "lb", "lt"].index(k)])))
    for k in ("kap", "off", "cinc"):
        idx = np.arange(len(G["obs"]))[::max(1, len(G["obs"]) // 4000)]
        for sgn in (1, -1):
            t2 = dict(th); t2[k] = th[k] + sgn * h; jobs.append((idx, t2, eps))
        rows.append(dict(element=-1, param=k, analytic=None, subset=idx))
    L = list(pool.map(_subset, jobs))
    for i, r in enumerate(rows):
        r["numeric"] = (L[2 * i] - L[2 * i + 1]) / (2 * h)
        if r["analytic"] is None:                                           # globals: analytic on the same subset
            r["analytic"] = None; r.pop("subset")
    el = [r for r in rows if r["element"] >= 0]
    err = [abs(r["analytic"] - r["numeric"]) / max(abs(r["numeric"]), 1e-2) for r in el]
    return dict(rows=el, globals=[r for r in rows if r["element"] < 0], max_rel=float(max(err)),
                PASS=bool(all(abs(r["analytic"] - r["numeric"]) <= max(1e-4 * abs(r["numeric"]), 1e-6) for r in el)))


TRUTH = dict(pf=0.05, pc=0.01, kap=0.002, off=0.01, cinc=0.005, sig=0.015)
INIT = dict(pf=0.1, pc=0.05, kap=0.0, off=0.0, cinc=0.0, sig=0.03)


def main(out, smoke):
    out = Path(out) / (("smoke" if smoke else "full") + ("" if START == "default" else "_file" if START.startswith("file:") else "_" + START) + ("" if GEN == "model" else "_" + GEN)); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(int(os.environ.get("CH23_SEED", "2300")))
    W = int(os.environ.get("WORKERS", "8")); iters = int(os.environ.get("CH23_ITERS", "150"))
    with RunRecord(out, dict(seed=int(os.environ.get("CH23_SEED", "2300")), relocate=RELOCATE, fine=FINE, joint=JOINT, start=os.path.basename(START), engine=ENGINE, generator=GEN, smoke=smoke, V=V, K=K, DELTA=DELTA, SP=SP, S0=S0, SD=SD, NQ=NQ, MMAX=MMAX, truth=TRUTH, init=INIT, iters=iters), []) as rec:
        P, off, tr, pl = scene(rng); o, u = firings(smoke); _init(P, off, pl, o, u, None)
        th_true = dict(d=tr["d"], lb=tr["lb"], lt=tr["lt"], **TRUTH); t0 = time.time()
        if GEN == "helios":                                               # generator 2: events from helios_gen.py
            ev = np.load(Path(os.environ["CH23_EVENTS"]) / ("smoke" if smoke else "full") / "events.npz")
            hv = np.load(Path(os.environ["CH23_EVENTS"]) / ("smoke" if smoke else "full") / "truth.npz")
            obs = [(int(a), float(b), float(c)) for a, b, c in zip(ev["c"], ev["r1"], ev["r2"])]
            present = hv["z"] & (hv["open_share"] < 1)
            tr = dict(tr, d=np.zeros(len(tr["d"])), lt=_logit(hv["t"]), z=present); th_true = dict(th_true, d=tr["d"], lt=tr["lt"])
        else:
            obs = simulate(o, u, th_true, tr["z"], rng)
        _init(P, off, pl, o, u, obs)
        counts = np.bincount([c for c, *_ in obs], minlength=3).tolist(); log("firings", len(obs), "events none/one/two", counts, round(time.time() - t0, 1))
        with ProcessPoolExecutor(W, initializer=_init, initargs=(P, off, pl, o, u, obs)) as pool:
            nch = 8 * W; nE = len(tr["d"]); pool.submit(int).result()      # the processes start before any thread does
            # standard errors at the truth (before any fit): outer-product information with existence known
            St = epass(pool, th_true, tr["z"].astype(float), True, nch)
            se = np.full((nE, 3), np.inf)
            for j in np.nonzero(St["reach"] >= 20)[0]:
                k = np.nonzero(np.diag(St["B"][j]) > 0)[0]                # a parameter with no information keeps se = inf
                if len(k):                                                # variance along informative directions
                    se[j, k] = se_informative(St["B"][j][np.ix_(k, k)])   # (History: full run, negative variance)
            reach = St["reach"]; well = (reach >= 20) & tr["z"]
            few = [p_["name"] for i, p_ in enumerate(P) if p_["name"] != "bin" and ((pl == i) & well).sum() < 3]
            if few:                                                       # answerability: every material must be tested
                raise SystemExit(f"fewer than 3 elements reached by 20 firings on {few}: the run cannot answer B3")
            log("truth bound", St["L"], "skipped", St["skipped"], "well-observed", int(well.sum()), "median se d (mm)", 1e3 * float(np.median(se[well, 0])))
            th = dict(d=np.zeros(nE), lb=np.full(nE, np.log(0.2)), lt=np.zeros(nE), **INIT); eps = np.full(nE, 0.9); active = reach > 0
            if START == "default":                                        # elements from the data (History, run 11)
                th["lt"] = data_start(o, u, obs, nE)[1]                   # offsets stay 0: echo positions carry the
                                                                          # range error (data_start check, History)
            if START == "truth":                                          # cause tests only (History)
                th = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in th_true.items()}; eps = np.where(tr["z"], 0.99, 0.01)
            elif START == "globals":
                th.update(TRUTH)
            elif START == "elements":
                for k in ("d", "lb", "lt"):
                    th[k] = tr[k].copy()
            elif START == "glass":
                gm = pl == [p_["name"] for p_ in P].index("glass")
                for k in ("d", "lb", "lt"):
                    th[k][gm] = tr[k][gm]
            if START.startswith("file:"):                                # continue from a saved fit (cause tests)
                z_ = np.load(START[5:]); eps = z_["eps"]; th = {k: (z_[k].copy() if z_[k].ndim else float(z_[k])) for k in z_.files if k != "eps"}
            S = epass(pool, th, eps, True, nch); hist = [S["L"] + prior_entropy(eps)]; steps = []
            B2 = None; start = dict(d=1.0, lbt=1.0, globals=1.0)              # each block starts at twice its last accepted step
            burn = 0 if START.startswith("file:") else EPS_BURN; lam = 0.1
            for it in range(iters):
                if RELOCATE and it >= burn and (it - burn) % RELOCATE == 0 and it < iters - 10:
                    t1 = time.time(); th, eps, S, Lr, nm = relocate(pool, th, eps, S, nch); hist.append(Lr); log("relocate", nm, "elements, bound", Lr, "s", round(time.time() - t1))
                if FINE and it >= burn and (it - burn) % FINE == 0 and it < iters - 5:
                    t1 = time.time(); th, eps, S, Lr, nm = relocate(pool, th, eps, S, nch, True); hist.append(Lr); log("fine", nm, "elements, bound", Lr, "s", round(time.time() - t1))
                if JOINT and it >= burn + JOINT and (it - burn) % JOINT == 0:
                    t1 = time.time(); th, S, Lj, lam, h = joint_step(pool, th, eps, S, nch, lam); hist.append(Lj); log("joint", "bound", Lj, "damping", lam, "tries", h, "off", th["off"], "cinc", th["cinc"], "s", round(time.time() - t1))
                if S["tables"] is None:                                   # a pass of quick.py that left them out
                    S = epass(pool, th, eps, True, nch)
                bt = (__import__("labs.ch23.fast", fromlist=["x"]).bound_from_tables if ENGINE != "reference" else bound_from_tables)
                Lt = bt(S["tables"], eps)                                 # same state as hist[-1]: must agree
                if abs(Lt - hist[-1]) > 1e-9 * abs(hist[-1]):
                    log("bound mismatch before eps step", Lt, hist[-1], "kernel", S["L"] + prior_entropy(eps), "iteration", it)
                if it < burn:                                         # existence held while elements adapt
                    Le, he = hist[-1], -1
                else:
                    eps, Le, he = (__import__("labs.ch23.fast", fromlist=["x"]).eps_step if ENGINE != "reference" else eps_step)(S["tables"], eps, active)
                    if he < 13:                                           # S was weighted by the old eps: refresh it
                        S = epass(pool, th, eps, "lean" if ENGINE == "quick" else True, nch)
                if it == 0:
                    S = epass(pool, th, eps, True, nch); B2 = grad_check(pool, th, eps, S, np.random.default_rng(2301), 20 if smoke else 60); log("B2", B2["max_rel"], B2["PASS"])
                L0, hs = Le, {}; hist.append(Le)
                for part in ("d", "lbt"):                                  # element blocks: acceptance per element
                    th, S, L0, share = element_block(pool, th, eps, S, part, HALV_D if part == "d" else HALV, nch)
                    hist.append(L0); hs[part] = share
                for part in ("globals",):
                    step = start[part]; nh = HALV
                    for h in range(nh):
                        cand = mstep(th, S, step, part); S2 = epass(pool, cand, eps, True, nch); L2 = S2["L"] + prior_entropy(eps)
                        if L2 >= L0:
                            break
                        step /= 2
                    else:
                        cand, S2, L2, h = th, S, L0, nh
                    start[part] = min(1.0, 2 * step) if h < nh else start[part]
                    th, S, L0 = cand, S2, L2; hist.append(L2); hs[part] = h
                steps.append(dict(eps_halvings=he, d_accepted=hs["d"], lbt_accepted=hs["lbt"], global_halvings=hs["globals"], bound=L0))
                log("iter", it, "bound", L0, "eps halvings", he, "d accepted", round(hs["d"], 3), "lbt accepted", round(hs["lbt"], 3), "global halvings", hs["globals"],
                    "sig", th["sig"], "pf", th["pf"], "pc", th["pc"], "kap", th["kap"], "off", th["off"], "cinc", th["cinc"])
                if abs(hist[-1] - hist[-5]) < 1e-8 * abs(hist[-1]):
                    break
        np.savez_compressed(out / "fit.npz", eps=eps, **{k: np.asarray(v) for k, v in th.items()})   # before any check
        h_ = np.array(hist); B1 = dict(bounds=hist, min_step=float(np.diff(h_).min()), PASS=bool(np.all(np.diff(h_) >= -1e-9 * np.abs(h_[1:]))))
        res3 = {}
        for c, k in enumerate(("d", "lb", "lt")):
            e = (th[k] - tr[k]) / se[:, c]; m = well & np.isfinite(se[:, c])
            res3[k] = dict(n=int(m.sum()), share_within_3se=float((np.abs(e[m]) <= 3).mean()) if m.any() else None,
                           median_abs_error=float(np.median(np.abs(th[k] - tr[k])[m])) if m.any() else None, median_se=float(np.median(se[m, c])) if m.any() else None)
        cls = reach >= 20; ex = dict(n=int(cls.sum()), accuracy=float(((eps > 0.5) == tr["z"])[cls].mean()))
        B3 = dict(**res3, existence=ex, PASS=bool(all(v["share_within_3se"] is not None and v["share_within_3se"] >= 0.9 for v in res3.values()) and ex["accuracy"] >= 0.95))
        n = S["n"]; seb = lambda p: np.sqrt(p * (1 - p) / n)
        sig_ml, p_ = th["sig"], spent(S, th["sig"]); th["sig"] = float(sig_ml * np.sqrt(S["sw"] / (S["sw"] - p_)))   # unbiased divisor (diag_dof.py)
        Xi = np.linalg.inv(S["X"]) * th["sig"] ** 2; sew = np.sqrt(np.diag(Xi))
        g4 = dict(pf=(th["pf"], TRUTH["pf"], float(seb(TRUTH["pf"]))), pc=(th["pc"], TRUTH["pc"], float(seb(TRUTH["pc"]))),
                  kap=(th["kap"], TRUTH["kap"], float(sew[0])), off=(th["off"], TRUTH["off"], float(sew[1])), cinc=(th["cinc"], TRUTH["cinc"], float(sew[2])),
                  sig=(th["sig"], TRUTH["sig"], float(th["sig"] / np.sqrt(2 * (S["sw"] - p_)))))
        B4 = dict(values={k: dict(estimate=float(a), truth=b, se=c) for k, (a, b, c) in g4.items()}, sigma_ml=float(sig_ml), spent=p_, PASS=bool(all(abs(a - b) <= 3 * c for a, b, c in g4.values())))
        res = dict(firings=len(obs), events=counts, skipped=int(St["skipped"]), elements=int(nE), well_observed=int(well.sum()), iterations=len(steps), steps=steps,
                   answerable=bool(np.median(se[well, 0]) < 0.005), median_se_d_mm=1e3 * float(np.median(se[well, 0])), B1=B1, B2=B2, B3=B3, B4=B4,
                   per_material={P[i]["name"]: dict(elements=int(((pl == i) & well).sum()), median_abs_d_mm=1e3 * float(np.median(np.abs(th["d"] - tr["d"])[(pl == i) & well])) if ((pl == i) & well).any() else None,
                                                    median_t_true=float(np.median(expit(tr["lt"])[(pl == i) & well])) if ((pl == i) & well).any() else None,
                                                    median_t_est=float(np.median(expit(th["lt"])[(pl == i) & well])) if ((pl == i) & well).any() else None)
                                 for i in range(len(P))}, seconds=round(time.time() - t0, 1))
        res["PASS"] = bool(B1["PASS"] and B2["PASS"] and B3["PASS"] and B4["PASS"])
        if GEN == "helios":                                               # G1-G4 of helios_gen.py replace B3, B4
            res["B3"]["note"] = res["B4"]["note"] = "generator 2: not a check (truth is not the model's)"
            seE = np.full(nE, np.inf)
            for j in np.nonzero(reach >= 20)[0]:                          # variance of d along the informative
                lam, V_ = np.linalg.eigh(S["B"][j]); ok_ = lam > 1e-12 * max(lam.max(), 1e-300)   # directions only
                if ok_.any() and S["B"][j][0, 0] > 0:
                    seE[j] = np.sqrt(float((V_[0, ok_] ** 2 / lam[ok_]).sum()))
            wg = (reach >= 20) & tr["z"]; fin = wg & np.isfinite(seE)
            G1 = dict(n=int(wg.sum()), median_abs_d_mm=1e3 * float(np.median(np.abs(th["d"][wg]))), share_within_3se=float((np.abs(th["d"][fin]) <= 3 * seE[fin]).mean()),
                      n_with_se=int(fin.sum()))
            G1["PASS"] = bool(G1["median_abs_d_mm"] < 5 and G1["share_within_3se"] >= 0.9)
            G2 = dict(n=int((reach >= 20).sum()), accuracy=float(((eps > 0.5) == tr["z"])[reach >= 20].mean())); G2["PASS"] = bool(G2["accuracy"] >= 0.95)
            por = np.isin(pl, [i for i, p_ in enumerate(P) if p_["name"] in ("glass", "hedge front", "hedge middle", "hedge back")]) & wg
            G3 = dict(n=int(por.sum()), median_abs_t_error=float(np.median(np.abs(expit(th["lt"][por]) - expit(tr["lt"][por])))) if por.any() else None)
            G3["PASS"] = bool(G3["median_abs_t_error"] is not None and G3["median_abs_t_error"] < 0.10)
            G4 = dict(sig=th["sig"], pf=th["pf"], pc=th["pc"], kap=th["kap"], off=th["off"], cinc=th["cinc"])
            G4["PASS"] = bool(abs(th["sig"] - 0.015) <= 0.003 and th["pf"] < 0.01 and th["pc"] < 0.01 and abs(th["kap"]) < 0.001 and abs(th["off"]) < 0.005 and abs(th["cinc"]) < 0.005)
            res.update(G1=G1, G2=G2, G3=G3, G4=G4, PASS=bool(B1["PASS"] and B2["PASS"] and G1["PASS"] and G2["PASS"] and G3["PASS"] and G4["PASS"]))
        rec.extra["PASS"] = res["PASS"]
        (out / "batch.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k not in ("steps",)}, indent=1, default=float)[:6000])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
