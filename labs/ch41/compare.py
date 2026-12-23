"""Chapters 41.1 and 41.2: the error bar of a difference of two trajectories, walks against sites, and why a kept part of the
poses has a larger error.

    python -W error -m labs.ch41.compare OUT.json [--smoke]

A  kb04 and oq01: this course's loop-closed trajectory minus VILENS-SLAM, at the times of the latter. Blocks of time are drawn
   with replacement, (fixed) with the errors left as one fit to all poses gave them, (refit) with both trajectories fitted
   again to the poses drawn.
B  Which of the two error bars is right? Made-up errors on the kb04 path, many times: for each trajectory three independent
   Gaussian series, exponentially correlated over TAU = 20 s (the correlation measured in Section 41.2), of 0.127 and 0.155 m
   ATE. The true standard error is the spread of the difference over the repetitions. No correlation between the two
   trajectories is put in.
C  Table 3 of the dataset paper, VILENS-SLAM minus HBA on eleven walks (authors' pairing): sign and signed-rank test over walks,
   and over the means of the four sites.
D  Blenheim Palace 05: the ATE over all poses, over the kept ones, over all with the first 30 s given the weight they have
   among the kept ones, and over as many poses drawn at random.
Rules, written before the first run of this program. A review had measured A and D before, so A, C and D are not blind; B is.
 R1 (known answers, from the pages) ATE of Blenheim Palace 05 0.957 m over all poses and 1.052 m with the nearest pairing, to
    1 mm; the differences -0.029 (kb04) and +0.094 m (oq01) to 1 mm; Wilcoxon over eleven walks as the page prints it (< 0.05)
 S1 (B) an error bar is called too small if its mean over the repetitions is under 0.9 of the true standard error. The page
    may say that holding the fit fixed is the fault only if fixed is too small and refit is nearer to the truth
 S2 (B, added after the smoke run, in which both error bars were too small, 0.78 and 0.79 of the truth, and before the full run)
    a 5 % test should reject in 5 % of the repetitions when the true difference is subtracted. Reported for |d| > 1.96 fixed and for
    |d| > Student's limit x refit; a rule that rejects in more than 10 % is not to be recommended on the page
 D1 "the first 30 s explain the rise" needs a share of at least two thirds
SMOKE (--smoke): the same with 200 draws and 40 repetitions.
"""
import json, sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, t as student, wilcoxon

from recon3d import spires as SP
from recon3d.metrics import ate, fitted, interpolated, nearest, rms

ROOT = Path(__file__).resolve().parents[2]
OURS = {"kb04": "results/ch30/full/lio/gnc-tum.txt", "oq01": "results/ch40/oq01/loops/gnc-tum.txt"}
BP05, TAU = "2024-03-14-blenheim-palace-05", 20.0


def load(walk, name):
    return SP.tum(SP.ROOT / "sequences" / walk / "processed/trajectory" / f"{name}-tum.txt")


def common(key):
    d = SP.seq_dir(key) / "processed/trajectory"; t, G, B = interpolated(SP.tum(d / "gt-tum.txt"), SP.tum(d / "vilens-slam-tum.txt"))
    A = SP.interp(*SP.tum(ROOT / OURS[key]), t, max_gap=1.0); ok = np.isfinite(A[:, 0, 0]); return t[ok], G[ok], A[ok], B[ok]


def errors(G, T):
    return np.linalg.norm(fitted(G, T) - G[:, :3, 3], axis=1)


def boot(t, G, A, B, block, n, g):
    """n draws of the difference of the two ATE, with the fits fixed and with new fits; the number of blocks."""
    b = np.floor((t - t[0]) / block).astype(int); rows = [np.flatnonzero(b == x) for x in np.unique(b)]; a2, b2 = errors(G, A) ** 2, errors(G, B) ** 2; out = np.empty((n, 2))
    for k in range(n):
        i = np.concatenate([rows[j] for j in g.integers(0, len(rows), len(rows))])
        out[k] = np.sqrt(a2[i].mean()) - np.sqrt(b2[i].mean()), rms(errors(G[i], A[i])) - rms(errors(G[i], B[i]))
    return out, len(rows)


def noisy(G, t, size, g):
    """The poses G with position errors correlated over TAU; `size` is the RMS length of the error."""
    w = np.exp(-np.diff(t) / TAU)[:, None]; e = g.normal(size=(len(t), 3)); x = e.copy()
    for i in range(1, len(t)):
        x[i] = w[i - 1] * x[i - 1] + np.sqrt(1 - w[i - 1] ** 2) * e[i]
    T = G.copy(); T[:, :3, 3] += x * size / np.sqrt(3); return T


def simulate(t, G, reps, n, g):
    d, se = [], []
    for _ in range(reps):
        A, B = noisy(G, t, 0.14, g), noisy(G, t, 0.17, g)                 # about 0.127 and 0.155 m are left after the fit
        d.append(rms(errors(G, A)) - rms(errors(G, B))); se.append(boot(t, G, A, B, 60, n, g)[0].std(0))
    true, m = float(np.std(d, ddof=1)), np.mean(se, 0); k = len(np.unique(np.floor((t - t[0]) / 60))); off = np.abs(np.array(d) - np.mean(d)); se = np.array(se)
    rate = lambda s, limit: float(np.mean(off > limit * s))
    return dict(repetitions=reps, true_se_m=true, true_se_rel_error=float(1 / np.sqrt(2 * (reps - 1))), fixed_mean_se_m=float(m[0]), refit_mean_se_m=float(m[1]),
                fixed_ratio=float(m[0] / true), refit_ratio=float(m[1] / true), fixed_too_small=bool(m[0] < .9 * true), refit_too_small=bool(m[1] < .9 * true), rejects=dict(fixed_normal=rate(se[:, 0], 1.96), refit_normal=rate(se[:, 1], 1.96),
                fixed_student=rate(se[:, 0], student.ppf(.975, k - 1)), refit_student=rate(se[:, 1], student.ppf(.975, k - 1))), refit_nearer=bool(abs(m[1] - true) < abs(m[0] - true)))


def main(out, smoke):
    g = np.random.default_rng(41); n = 200 if smoke else 2000; res = dict(smoke=smoke, draws=n, difference={})
    for key in OURS:
        t, G, A, B = common(key); d = rms(errors(G, A)) - rms(errors(G, B)); r = res["difference"][key] = dict(poses=len(t), difference_m=d, blocks={})
        for block in (30, 60, 90):
            x, k = boot(t, G, A, B, block, n, g); s = x.std(0)
            r["blocks"][block] = dict(number=k, fixed_se_m=float(s[0]), refit_se_m=float(s[1]), fixed_ratio=float(abs(d) / s[0]), refit_ratio=float(abs(d) / s[1]),
                                      refit_95=np.percentile(x[:, 1], [2.5, 97.5]).tolist(), limit_of_student=float(student.ppf(.975, k - 1)))
        print(key, json.dumps(r, indent=1))
    t, G, _, _ = common("kb04"); res["simulation"] = simulate(t, G, 40 if smoke else 400, 100 if smoke else 300, g); print("B", res["simulation"])
    names = sorted(p.parents[2].name for p in (SP.ROOT / "sequences").glob("*/processed/trajectory/hba-tum.txt"))
    gain = np.array([np.subtract(*[ate(load(w, "gt"), load(w, s), pair=nearest)[0] for s in ("vilens-slam", "hba")]) for w in names])
    site = np.array([w[11:-3] for w in names]); mean = {str(s): float(gain[site == s].mean()) for s in np.unique(site)}; m = np.array(list(mean.values()))
    test = lambda x: dict(n=len(x), wins=int((x > 0).sum()), sign_p=float(binomtest(int((x > 0).sum()), len(x)).pvalue), signed_rank_p=float(wilcoxon(x).pvalue), smallest_p=2.0 ** (1 - len(x)))
    res["published"] = dict(gain_m=dict(zip(names, gain.tolist())), walks=test(gain), site_means_m=mean, sites=test(m)); print("C", res["published"])
    ref, est = load(BP05, "gt"), load(BP05, "vilens-slam"); t, G, T = interpolated(ref, est); kept = np.isin(t, ate(ref, est, pair=nearest)[2]); e = errors(G, T); first = t - t[0] < 30
    whole, part, w = rms(e), rms(errors(G[kept], T[kept])), first[kept].mean(); weighted = float(np.sqrt(w * (e[first] ** 2).mean() + (1 - w) * (e[~first] ** 2).mean())); draws = []
    for _ in range(n):
        i = np.sort(g.choice(len(t), kept.sum(), replace=False)); draws.append(rms(errors(G[i], T[i])))
    f = lambda s: dict(all=rms(e[s]), kept=rms(e[s & kept]), n=int(s.sum()), n_kept=int((s & kept).sum()))
    res["kept"] = dict(all_m=whole, kept_m=part, nearest_m=ate(ref, est, pair=nearest)[0], first_30s_weighted_m=weighted, share_explained=(weighted - whole) / (part - whole),
                       first=f(first), rest=f(~first), random_mean_m=float(np.mean(draws)), random_sd_m=float(np.std(draws)), random_reaching_kept=float(np.mean(np.array(draws) >= part)))
    print("D", res["kept"])
    d = res["difference"]; res["R1"] = dict(PASS=bool(abs(whole - .957) < 1e-3 and abs(res["kept"]["nearest_m"] - 1.052) < 1e-3 and abs(d["kb04"]["difference_m"] + .029) < 1e-3
                                                     and abs(d["oq01"]["difference_m"] - .094) < 1e-3 and res["published"]["walks"]["signed_rank_p"] < .05))
    s = res["simulation"]; res["S1_rule"] = "the fixed fit is the fault" if s["fixed_too_small"] and s["refit_nearer"] else "not shown"
    res["D1_rule"] = "explains it" if res["kept"]["share_explained"] >= 2 / 3 else "explains a part"; print("R1", res["R1"], "|", res["S1_rule"], "|", res["D1_rule"])
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
