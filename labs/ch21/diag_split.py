"""Chapter 21, cause test: why two summation orders give different EM estimates on real squares.

    python -W error -m labs.ch21.diag_split RUNS_DIR

Found when the threaded E-step (smoke run 4) was compared with the chunked one (smoke run 3): gauss and vb agree to
1e-16, but mix and t differ in pi and nu at 1e-5, and one square has 62 more triangles. Rounding of order 1e-16
cannot grow that far in 300 iterations at a stable fixed point. Hypothesis: some voxels start at a point where the
voxel's own log-likelihood curves upwards (a local minimum in mu_v, for example the mean of two distances more than
2 sigma apart). There any perturbation grows, and the summation order decides which way mu_v falls.
Test, written before running: fit mix on the largest smoke square twice, from the voxel means and from the voxel
means plus Gaussian noise of 1e-12 m (far below anything measured, far above rounding). Prediction: of the voxels
whose estimates differ by more than 1 mm, at least 90 % have a positive second derivative of their log-likelihood at
the starting mean, against a much smaller share of all voxels.
History: the first version compared BLOCKS = 64 with BLOCKS = 1. Blocks end at voxel boundaries, so every voxel's
sums are added in the same order either way; the two fits were identical (0 voxels differ) and tested nothing. That
run failed the test's own requirement that some voxels differ. The perturbation above replaced it.
Result of the perturbation run: 13,681 of 717,375 voxels differ by more than 1 mm (up to 300 mm) and pi moves from
0.73035 to 0.73125; 81.4 % of the differing voxels start at positive curvature against 14.9 % of all. The prediction
(>= 90 %) FAILED and stays failed. Second hypothesis, written before the next run: a voxel whose distances all go to
the uniform part has a flat likelihood in mu_v and can drift anywhere. Prediction: of the differing voxels that do not
start at positive curvature, at least 90 % end with a total responsibility sum_i r_i below 0.5 in at least one of
the two fits.
Result: 2,540 differing voxels do not start at positive curvature, and none of them is flat (0 %). The second
prediction FAILED and stays failed. Third hypothesis, written before the next run: pi is shared, so the voxels that
fall one way or the other move pi (0.73035 against 0.73125), and a voxel whose log-likelihood in mu_v has two or more
local maxima can change maximum when pi moves. Prediction: at least 90 % of those 2,540 voxels have two or more local
maxima at the final pi of either fit (grid of 1 mm on [-0.3, 0.3] m), against a control of 5,000 voxels that do not
differ, drawn at random.
Result: 99.7 % of the 2,540 have two or more local maxima, against 25.7 % of the control. The third prediction
passes. Together: 81.4 % of the voxels that move start at a minimum of their own likelihood, and almost all of the
rest have several maxima and change maximum when pi moves. 1.9 % of the voxels of this square (13,681 of 717,375) are
decided by a perturbation of 1e-12 m.
"""
import json, sys
from pathlib import Path
import numpy as np
import labs.ch21.em as E
import labs.ch20.obs as O20
import labs.ch15.accumulate as A
import labs.ch16.surfaces as M


def curvature(inv, d, nv, mu, sigma, pi):
    """Second derivative in mu_v of sum_i log(pi N(d_i; mu_v, s2) + (1 - pi) / 2T), per voxel."""
    g = pi * np.exp(-0.5 * (d - mu[inv]) ** 2 / sigma ** 2) / np.sqrt(2 * np.pi * sigma ** 2); u = (1 - pi) / (2 * E.T)
    z = (d - mu[inv]) / sigma ** 2; f = g + u
    d1 = g * z / f; d2 = g * (z * z - 1 / sigma ** 2) / f - d1 * d1
    return np.bincount(inv, d2, nv)


def main(runs):
    root20 = Path(runs) / "ch20/obs"; out20 = root20 / "smoke"; A.init(); M.init(out20)
    r18 = Path(runs) / "ch18/fusion/smoke/fusion.json"
    r18 = r18 if r18.exists() else Path(__file__).resolve().parents[2] / "results/ch18/fusion/smoke/fusion.json"
    sqs, *_ = O20.prepare(root20, out20, True, np.random.default_rng(2000), json.loads(r18.read_text()))
    got = {}

    def grab(Ob, Pb, lo_k, hi_k):
        u, inv, d, sw = E.distances(Ob, Pb, lo_k, hi_k); got.setdefault(len(d), (inv, d, len(u)))
        g = E.gauss(inv, d, len(u)); return u, g, np.bincount(inv, minlength=len(u)).astype(float)
    hook = O20.huber_fuse; O20.huber_fuse = grab
    for sq in sqs:
        O20.job((("real", "huber", 1, 0), sq, False))
    O20.huber_fuse = hook
    inv, d, nv = got[max(got)]; g = E.gauss(inv, d, nv)
    a = E.em_mix(inv, d, nv, g, sigma=E.SIGMA, free_sigma=False)
    b = E.em_mix(inv, d, nv, g + np.random.default_rng(2102).normal(0, 1e-12, nv), sigma=E.SIGMA, free_sigma=False)
    diff = np.abs(a["mu"] - b["mu"]) > 1e-3; c = curvature(inv, d, nv, g, E.SIGMA, 0.9) > 0
    W = np.bincount(inv, minlength=nv)

    def resp(fit):
        lg = np.log(fit["pi"]) - 0.5 * np.log(2 * np.pi * E.SIGMA ** 2) - 0.5 * (d - fit["mu"][inv]) ** 2 / E.SIGMA ** 2
        lu = np.log1p(-fit["pi"]) - E.LOG2T; return np.bincount(inv, np.exp(lg - np.logaddexp(lg, lu)), nv)
    flat = (resp(a) < 0.5) | (resp(b) < 0.5); rest = diff & ~c
    res = dict(voxels=int(nv), updates=int(len(d)), pi=[a["pi"], b["pi"]], max_mu_diff_mm=1e3 * float(np.abs(a["mu"] - b["mu"]).max()),
               differ_1mm=int(diff.sum()), share_positive_curvature_all=float(c.mean()),
               share_positive_curvature_among_differing=float(c[diff].mean()) if diff.any() else None,
               median_count_differing=float(np.median(W[diff])) if diff.any() else None, median_count_all=float(np.median(W)))
    res["share_positive_curvature_among_differing_PASS"] = bool(diff.any() and res["share_positive_curvature_among_differing"] >= 0.9)
    res.update(differing_without_positive_curvature=int(rest.sum()), share_flat_among_them=float(flat[rest].mean()) if rest.any() else None,
               share_flat_all=float(flat.mean()), share_flat_among_differing=float(flat[diff].mean()) if diff.any() else None,
               share_explained=float((c | flat)[diff].mean()) if diff.any() else None)
    res["second_hypothesis_PASS"] = bool(rest.any() and res["share_flat_among_them"] >= 0.9)
    o = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(W)]; grid = np.arange(-0.3, 0.3005, 0.001)

    def modes(v, pi):
        x = d[o[st[v]:st[v + 1]]]; lg = np.log(pi) - 0.5 * np.log(2 * np.pi * E.SIGMA ** 2) - 0.5 * (x[None] - grid[:, None]) ** 2 / E.SIGMA ** 2
        L = np.logaddexp(lg, np.log1p(-pi) - E.LOG2T).sum(1); return int(((L[1:-1] > L[:-2]) & (L[1:-1] > L[2:])).sum())
    ctl = np.random.default_rng(2103).choice(np.nonzero(~diff)[0], 5000, replace=False)
    multi = lambda vs: np.array([max(modes(v, a["pi"]), modes(v, b["pi"])) >= 2 for v in vs])
    mr, mc = multi(np.nonzero(rest)[0]), multi(ctl)
    res.update(share_multimodal_rest=float(mr.mean()), share_multimodal_control=float(mc.mean()))
    res["third_hypothesis_PASS"] = bool(len(mr) and mr.mean() >= 0.9)
    res["PASS"] = bool(res["share_positive_curvature_among_differing_PASS"])
    out = Path(runs) / "ch21/diag_split"; out.mkdir(parents=True, exist_ok=True); (out / "diag_split.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
