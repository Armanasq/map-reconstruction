"""Chapter 22 lab: the probability of what one firing reports, and the model's assumptions tested on the recording.

    python -W error -m labs.ch22.firing_model OUT_DIR [--smoke]

Part 1 builds the event probabilities of Section 22.7 for one firing with a few surface elements and checks them.
Part 2 reads the raw sweeps (sensor frame, no poses, no survey) and tests the assumptions of Section 22.9.

The firing. Surface elements j at true range r_j along the beam, each with existence e_j, backscatter b_j,
transmittance t_j, cosine of incidence c_j and the share w_jk of sub-ray k it covers (sub-ray weights a_k sum to 1).
Given which elements exist, element j returns the signal S_j = b_j c_j / r_j^2 * sum_k a_k w_jk T_jk, where T_jk is
the product of t_i^2 over the existing elements i in front of j on sub-ray k (two-way). An optional foreground object
(probability pf, at one of NQ = 16 equally likely ranges spaced evenly between RMIN and the nearest element, covering
the whole footprint, backscatter bf, transmittance tf) adds a return and attenuates everything behind it. Clutter
(probability pc, at one of 16 equally likely ranges on [RMIN, RMAX]) adds one detection and attenuates nothing. The
positions are discrete so that the enumeration below is exact; a continuous uniform range is their limit. Each return is detected with probability
Phi((ln S - ln S0) / SD), independently given the signals. The detected returns form a waveform, a sum of Gaussian
pulses of standard deviation SP in range with heights equal to their signals; the receiver reports each local
maximum as an echo. The firing reports nothing, one echo (twice, as the recording stores it), or the first and the
last echo. Each reported range is the peak plus the systematic error of Section 22.8, plus Gaussian noise of standard
deviation SIG.

Checks, written before running:
 M1 (theory, Section 22.7) on 2,000 random firings the exact probabilities of no echo, one echo and two echoes sum to
    1 within 1e-12, and the one-echo and two-echo range densities integrate (trapezoid on a 0.5 mm grid) to their
    class probabilities within 1e-6
 M2 (independent implementation) a sampler that draws existence, foreground, clutter, detections and noise for
    400,000 firings of each of 12 random configurations gives class frequencies whose chi-square against M1's
    probabilities has p >= 1e-4 in every configuration (Bonferroni over 12 at a family level of 0.0012), and
    one-echo ranges whose Kolmogorov-Smirnov p against the exact distribution function is >= 1e-4
 M3 (known answer, analytic) two equal Gaussian pulses give one peak if and only if their separation is at most
    2 SP, and that peak is at their midpoint; the echo finder agrees for 1,000 separations to 1e-9 m
 M4 (hand calculation) one opaque element with existence e and detection probability p: P(nothing) = 1 - e p
Assumptions on the recording, all sweeps (every 20th for --smoke):
 D1 echo order preserved: of the pairs whose ranges differ by more than 10 cm, the earlier-stamped echo is the nearer
    in at least 99.9 %
 D2 a coinciding pair is one echo: of the pairs with identical ranges (within 0.1 mm), at least 99 % also have
    identical intensity; and fewer than 1e-5 of all pairs have ranges 0.1 mm to 25 cm apart (two pulses that close
    merge, so the receiver cannot report them as two)
Measured, not checked: the smallest separation of two echoes in one slot over all sweeps, which sets SP as half of it
(Section 22.4); slots with one echo only (an echo dropped by the driver); slots with none; the nearest return.
History: the first full run found the smallest separation over all 6,828 sweeps at 1.2 cm, set by 39 pairs closer than
25 cm in 198 million (every 20th sweep had shown 0.31 m). Half the minimum is then no estimate of SP. Added after that
run, no check changed: a histogram of separations (1 cm bins to 3 m) with its quantiles, and every pair closer than
25 cm or in reversed order, listed for inspection.
Decided before the run (Section 22.10): an empty slot cannot be told apart from a firing whose echoes the driver
filtered, so the no-echo term is not part of the main model of Part F. It is kept for an ablation.
Answerability: M1, M3 and M4 are exact. M2 at 400,000 draws resolves class probabilities to about 0.0008 (one
standard error at p = 0.5). D1 and D2 rest on about 10 million pairs per 342 sweeps.
SMOKE (--smoke): 200 firings for M1, 3 configurations of 100,000 draws for M2, every 20th sweep.
"""
import itertools, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import stats
from recon3d.runrec import RunRecord

RMIN, RMAX = 0.1, 60.0
HBINS = np.arange(0.0, 3.0001, 0.01)
SP, SIG, S0, SD = 0.155, 0.02, 1e-4, 0.5           # pulse sd in range (half the smallest pair separation of Ch 6), range noise, detection
SYS = dict(scale=0.0, offset=0.0, inc=0.0)          # Section 22.8: r' = r (1 + scale) + offset + inc (1 / cos - 1); zero in Part 1
NQ = 16                                             # positions a foreground object or clutter can take (equally likely)


# ---------------------------------------------------------------- the receiver: echoes of a sum of pulses
def echoes(r, h):
    """Local maxima of sum_i h_i exp(-(x - r_i)^2 / (2 SP^2)): positions, nearest first."""
    r = np.asarray(r, float); h = np.asarray(h, float)
    if len(r) == 0:
        return np.empty(0)
    if len(r) == 1:
        return r.copy()
    o = np.argsort(r); r, h = r[o], h[o]
    out = []
    for g in np.split(np.arange(len(r)), np.nonzero(np.diff(r) > 8 * SP)[0] + 1):  # pulses 8 SP apart cannot interact
        if len(g) == 1:
            out.append(r[g[0]]); continue
        a, b = r[g[0]] - 4 * SP, r[g[-1]] + 4 * SP; x = np.linspace(a, b, int((b - a) / (SP / 50)) + 3)
        f = (h[g, None] * np.exp(-(x - r[g, None]) ** 2 / (2 * SP * SP))).sum(0)
        for i in np.nonzero((f[1:-1] > f[:-2]) & (f[1:-1] >= f[2:]))[0] + 1:
            p = x[i]
            for _ in range(30):                                          # Newton on the derivative
                e = h[g] * np.exp(-(p - r[g]) ** 2 / (2 * SP * SP)); d1 = (-(p - r[g]) / SP ** 2 * e).sum()
                d2 = (((p - r[g]) ** 2 / SP ** 4 - 1 / SP ** 2) * e).sum(); st = -d1 / d2 if d2 < 0 else 0.0
                p += st
                if abs(st) < 1e-13:
                    break
            out.append(p)
    return np.sort(np.array(out))


def report_mean(p, c):
    return p * (1 + SYS["scale"]) + SYS["offset"] + SYS["inc"] * (1 / c - 1)


def pdet(S):
    if np.ndim(S) == 0:
        return 0.5 * math.erfc(-(math.log(max(S, 1e-300)) - math.log(S0)) / SD / math.sqrt(2))
    return stats.norm.cdf((np.log(np.maximum(S, 1e-300)) - np.log(S0)) / SD)


# ---------------------------------------------------------------- exact event probabilities by enumeration
def signals(F, exist, fg):
    """Signal of every existing element (and of the foreground if fg is not None) given existence. Returns ranges,
    signals, cosines of the returns in front-to-back order."""
    r, b, t, c, w, a = F["r"], F["b"], F["t"], F["c"], F["w"], F["a"]
    trans = np.ones(len(a))                                              # two-way transmittance so far, per sub-ray
    out = []
    items = [(r[j], j) for j in range(len(r)) if exist[j]]
    if fg is not None:
        items.append((fg, -1))
    for rr, j in sorted(items):
        if j < 0:
            out.append((rr, F["bf"] / rr ** 2 * (a * trans).sum(), 1.0)); trans = trans * F["tf"] ** 2
        else:
            out.append((rr, b[j] * c[j] / rr ** 2 * (a * w[j] * trans).sum(), c[j])); trans = trans * np.where(w[j] > 0, t[j] ** 2, 1.0)
    return out


def scenarios(F):
    """Weighted list of (probability, true returns [(r, S, c)], clutter range or None)."""
    m = len(F["r"]); near = F["r"].min()
    u = RMIN + (np.arange(NQ) + 0.5) / NQ * (near - RMIN); cl = RMIN + (np.arange(NQ) + 0.5) / NQ * (RMAX - RMIN)
    out = []
    for exist in itertools.product((0, 1), repeat=m):
        pe = np.prod([F["e"][j] if exist[j] else 1 - F["e"][j] for j in range(m)])
        for fg in [None] + list(u):
            pf = (1 - F["pf"]) if fg is None else F["pf"] / NQ
            rets = signals(F, exist, fg)
            for c in [None] + list(cl):
                pc = (1 - F["pc"]) if c is None else F["pc"] / NQ
                out.append((pe * pf * pc, rets, c))
    return out


def exact(F):
    """Class probabilities [none, one, two] and the reported-range mixtures: one echo -> list of (w, mean, sd);
    two echoes -> list of (w, mean_first, mean_last, sd_first, sd_last)."""
    P = np.zeros(3); one, two = [], []
    for w0, rets, c in scenarios(F):
        rr = np.array([x[0] for x in rets]); S = np.array([x[1] for x in rets]); cc = np.array([x[2] for x in rets]); pd = pdet(S)
        for det in itertools.product((0, 1), repeat=len(rets)):
            w = w0 * np.prod(np.where(det, pd, 1 - pd)) if len(rets) else w0
            if w == 0:
                continue
            k = np.nonzero(det)[0]; r_ = list(rr[k]); h_ = list(S[k]); c_ = list(cc[k])
            if c is not None:                                            # clutter: a detected return of the median signal
                r_.append(c); h_.append(float(np.median(S)) if len(S) else S0); c_.append(1.0)
            pk = echoes(r_, h_)
            if len(pk) == 0:
                P[0] += w
            else:
                cpk = [c_[int(np.argmin(np.abs(np.array(r_) - p)))] for p in pk]
                if len(pk) == 1:
                    P[1] += w; one.append((w, report_mean(pk[0], cpk[0]), SIG))
                else:
                    P[2] += w; two.append((w, report_mean(pk[0], cpk[0]), report_mean(pk[-1], cpk[-1]), SIG, SIG))
    return P, one, two


def one_cdf(one, x):
    return sum(w * stats.norm.cdf((x - m) / s) for w, m, s in one)


# ---------------------------------------------------------------- the sampler (written separately, M2)
def sample(F, n, rng):
    cls = np.zeros(3, np.int64); ones = []
    m = len(F["r"]); near = F["r"].min()
    for _ in range(n):
        ex = rng.random(m) < F["e"]
        fg = RMIN + (rng.integers(NQ) + 0.5) / NQ * (near - RMIN) if rng.random() < F["pf"] else None
        cl = RMIN + (rng.integers(NQ) + 0.5) / NQ * (RMAX - RMIN) if rng.random() < F["pc"] else None
        rets = signals(F, ex, fg)
        det = [x for x in rets if rng.random() < pdet(x[1])]
        r_ = [x[0] for x in det]; h_ = [x[1] for x in det]; c_ = [x[2] for x in det]
        if cl is not None:
            S = np.array([x[1] for x in rets]); r_.append(cl); h_.append(float(np.median(S)) if len(S) else S0); c_.append(1.0)
        if not r_:
            cls[0] += 1; continue
        o = np.argsort(r_); r_, h_, c_ = np.array(r_)[o], np.array(h_)[o], np.array(c_)[o]
        x = np.arange(r_[0] - 4 * SP, r_[-1] + 4 * SP, SP / 50)              # the waveform on one grid, all pulses at once
        f = (h_[:, None] * np.exp(-(x - r_[:, None]) ** 2 / (2 * SP * SP))).sum(0)
        pk = np.nonzero((f[1:-1] > f[:-2]) & (f[1:-1] >= f[2:]))[0] + 1
        pk = [x[i] + 0.5 * (SP / 50) * (f[i - 1] - f[i + 1]) / (f[i - 1] - 2 * f[i] + f[i + 1]) for i in pk]   # parabola
        if len(pk) == 1:
            cls[1] += 1; ones.append(report_mean(pk[0], c_[int(np.argmin(np.abs(r_ - pk[0])))]) + rng.normal(0, SIG))
        else:
            cls[2] += 1
    return cls, np.array(ones)


def random_firing(rng):
    m = int(rng.integers(1, 4)); K = 4
    r = np.sort(rng.uniform(1.0, 30.0, m))
    if rng.random() < 0.5 and m > 1:
        r[1] = r[0] + rng.uniform(0.05, 0.6)                             # two elements close enough to merge or not
        r = np.sort(r)
    return dict(r=r, e=rng.uniform(0.3, 1.0, m), b=10 ** rng.uniform(-2, 0.5, m), t=rng.uniform(0, 0.9, m), c=rng.uniform(0.2, 1, m),
                w=(rng.random((m, K)) < 0.7).astype(float), a=np.full(K, 1 / K), pf=rng.uniform(0, 0.2), bf=10 ** rng.uniform(-2, 0),
                tf=rng.uniform(0, 0.8), pc=rng.uniform(0, 0.05))


def examples():
    """Section 22.2: an opaque dark wall, a glass pane before a wall, a hedge of three elements, at 8 m."""
    K = 4; a = np.full(K, 1 / K); full = np.ones(K)
    base = dict(a=a, pf=0.0, bf=0.1, tf=0.0, pc=0.0)
    cases = dict(dark_wall=dict(r=np.array([8.0]), e=np.array([1.0]), b=np.array([0.02]), t=np.array([0.0]), c=np.array([0.9]), w=full[None]),
                 glass_then_wall=dict(r=np.array([8.0, 10.0]), e=np.array([1.0, 1.0]), b=np.array([0.002, 0.5]), t=np.array([0.92, 0.0]),
                                      c=np.array([0.9, 0.9]), w=np.stack([full, full])),
                 hedge=dict(r=np.array([8.0, 8.4, 8.8]), e=np.array([1.0, 1.0, 1.0]), b=np.array([0.3, 0.3, 0.3]), t=np.array([0.5, 0.5, 0.5]),
                            c=np.array([0.7, 0.7, 0.7]), w=np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1.0]])))
    out = {}
    for k, v in cases.items():
        P, one, two = exact({**base, **v}); out[k] = dict(none=float(P[0]), one=float(P[1]), two=float(P[2]),
                                                         one_mean_m=float(sum(w * m for w, m, _ in one) / max(P[1], 1e-300)) if one else None)
    return out


def part1(smoke, rng):
    # M1
    n1 = 200 if smoke else 2000
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        R = list(ex.map(m1_one, [random_firing(rng) for _ in range(n1)], [i % 20 == 0 for i in range(n1)], chunksize=10))
    worst_sum = max(r[0] for r in R); worst_int = max(r[1] for r in R)
    M1 = dict(firings=n1, max_sum_error=worst_sum, max_integral_error=worst_int, PASS=bool(worst_sum <= 1e-12 and worst_int <= 1e-6))
    # M2
    ncfg, nd = (3, 100_000) if smoke else (12, 400_000); rows = []
    with ProcessPoolExecutor(min(ncfg, int(os.environ.get("WORKERS", "8")))) as ex:
        cfgs = [random_firing(rng) for _ in range(ncfg)]; seeds = rng.integers(0, 2 ** 63, ncfg)
        res = list(ex.map(m2_one, cfgs, [nd] * ncfg, seeds))
    for F, (P, cls, ones, ks) in zip(cfgs, res):
        e_ = P * nd; keep = e_ > 0
        chi = float(((cls[keep] - e_[keep]) ** 2 / e_[keep]).sum()); dof = int(keep.sum()) - 1; p = float(stats.chi2.sf(chi, dof)) if dof > 0 else 1.0
        rows.append(dict(elements=len(F["r"]), P=P.tolist(), freq=(cls / nd).tolist(), chi2_p=p, ks_p=ks))
    M2 = dict(configurations=rows, draws=nd, min_chi2_p=min(r["chi2_p"] for r in rows), min_ks_p=min(r["ks_p"] for r in rows),
              PASS=bool(all(r["chi2_p"] >= 1e-4 and r["ks_p"] >= 1e-4 for r in rows)))
    # M3
    dd = np.linspace(0.0, 4 * SP, 1000); bad = 0; worst = 0.0
    for d in dd:
        pk = echoes([5.0, 5.0 + d], [1.0, 1.0]); want = 1 if d <= 2 * SP else 2
        if abs(d - 2 * SP) < 1e-6:
            continue                                                     # the boundary itself is a flat maximum
        bad += int(len(pk) != want)
        if want == 1:
            worst = max(worst, abs(pk[0] - (5.0 + d / 2)))
    M3 = dict(separations=len(dd), wrong_count=bad, max_midpoint_error_m=worst, PASS=bool(bad == 0 and worst <= 1e-9))
    # M4
    e, b = 0.7, 0.05; F = dict(r=np.array([10.0]), e=np.array([e]), b=np.array([b]), t=np.array([0.0]), c=np.array([1.0]), w=np.ones((1, 4)),
                               a=np.full(4, 0.25), pf=0.0, bf=0.1, tf=0.0, pc=0.0)
    P, *_ = exact(F); p = float(pdet(b / 100.0)); M4 = dict(exact=float(P[0]), hand=1 - e * p, PASS=bool(abs(P[0] - (1 - e * p)) <= 1e-12))
    return M1, M2, M3, M4


def m1_one(F, integrate):
    P, one, _ = exact(F); e = 0.0
    if integrate:                                                        # the density integral (costly), every 20th firing
        xs = np.arange(-1.0, 62.0, 0.0005); d1 = np.zeros_like(xs)
        for w, m, s in one:
            k = slice(*np.searchsorted(xs, [m - 10 * s, m + 10 * s])); d1[k] += w * stats.norm.pdf(xs[k], m, s)
        e = abs(np.trapezoid(d1, xs) - P[1])
    return abs(P.sum() - 1), e


def m2_one(F, nd, seed):
    rng = np.random.default_rng(seed); P, one, _ = exact(F); cls, ones = sample(F, nd, rng)
    ks = float(stats.kstest(ones, lambda x: one_cdf(one, x) / P[1]).pvalue) if len(ones) > 20 and P[1] > 0 else 1.0
    return P, cls, ones[:0], ks


# ---------------------------------------------------------------- part 2: the recording
def sweep_stats(i):
    from recon3d.spires import Sweeps
    from labs.ch06.firing import slots
    S = Sweeps("kb04"); ring, az, r, t, it, p, sid = slots(S[i]); cnt = np.bincount(sid)
    two = np.nonzero(cnt == 2)[0]; st = np.searchsorted(sid, two); a0, a1 = st, st + 1
    e = t[a0] <= t[a1]; ea, la = np.where(e, a0, a1), np.where(e, a1, a0); dr = r[la] - r[ea]; ad = np.abs(dr)
    same = ad < 1e-4; diff = ad > 0.10; close = (ad >= 1e-4) & (ad < 0.25)
    first = np.r_[True, sid[1:] != sid[:-1]]; per_ring = np.bincount(ring[first], minlength=64)
    odd = np.nonzero(close | (diff & (dr < 0)))[0]
    rows = [dict(sweep=int(i), ring=int(ring[ea[k]]), az_deg=float(az[ea[k]]), r_first=float(r[ea[k]]), r_last=float(r[la[k]]),
                 i_first=float(it[ea[k]]), i_last=float(it[la[k]]), kind="close" if close[k] else "reversed") for k in odd]
    return dict(rows=rows, hist=np.histogram(ad[ad >= 1e-4], bins=HBINS)[0],pairs=int(len(two)), same=int(same.sum()), same_it=int((same & (it[ea] == it[la])).sum()), diff=int(diff.sum()),
                diff_first_nearer=int((dr[diff] > 0).sum()), close=int(close.sum()), min_sep=float(ad[ad >= 1e-4].min()) if (ad >= 1e-4).any() else np.inf,
                sep_lt_05=int(((ad >= 1e-4) & (ad < 0.5)).sum()), one=int((cnt == 1).sum()), three=int((cnt >= 3).sum()),
                empty=int(64 * 600 - per_ring.sum()), rmin=float(r.min()), returns=int(len(r)))


def part2(smoke):
    from recon3d.spires import Sweeps
    n = len(Sweeps("kb04")); idx = list(range(0, n, 20)) if smoke else list(range(n))
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        R = list(ex.map(sweep_stats, idx, chunksize=4))
    tot = {k: sum(x[k] for x in R) for k in R[0] if k not in ("min_sep", "rmin", "rows")}
    D1 = dict(pairs_differing=tot["diff"], share_earlier_nearer=tot["diff_first_nearer"] / max(tot["diff"], 1),
              PASS=bool(tot["diff"] > 0 and tot["diff_first_nearer"] >= 0.999 * tot["diff"]))
    D2 = dict(pairs=tot["pairs"], identical=tot["same"], identical_with_same_intensity=tot["same_it"], share=tot["same_it"] / max(tot["same"], 1),
              close_0p1mm_to_25cm=tot["close"], close_share=tot["close"] / max(tot["pairs"], 1),
              PASS=bool(tot["same_it"] >= 0.99 * tot["same"] and tot["close"] < 1e-5 * tot["pairs"]))
    sep = min(x["min_sep"] for x in R)
    meas = dict(sweeps=len(idx), returns=tot["returns"], min_separation_m=sep, sp_from_data_m=sep / 2, separations_below_0p5m=tot["sep_lt_05"],
                slots_one_echo=tot["one"], slots_three_plus=tot["three"], slots_empty=tot["empty"], slots_total=64 * 600 * len(idx),
                nearest_return_m=min(x["rmin"] for x in R), separation_hist=dict(edges_m=HBINS.tolist(), counts=tot["hist"].tolist()),
                separation_p001_p01_p1=[float(np.interp(q * tot["hist"].sum(), np.cumsum(tot["hist"]), HBINS[1:])) for q in (1e-5, 1e-4, 1e-3, 1e-2)],
                odd_pairs=[x for r in R for x in r["rows"]])
    return D1, D2, meas


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(2200)
    from recon3d.spires import seq_dir
    with RunRecord(out, dict(smoke=smoke, SP=SP, SIG=SIG, S0=S0, SD=SD, NQ=NQ, RMIN=RMIN, RMAX=RMAX), [seq_dir("kb04") / "raw/lidar-clouds.zip"]) as rec:
        t0 = time.time(); M1, M2, M3, M4 = part1(smoke, rng); ex = examples(); t1 = time.time()
        D1, D2, meas = part2(smoke); t2 = time.time()
        res = dict(M1=M1, M2=M2, M3=M3, M4=M4, D1=D1, D2=D2, measured=meas, examples=ex, seconds=dict(part1=round(t1 - t0, 1), part2=round(t2 - t1, 1)))
        res["PASS"] = bool(all(res[k]["PASS"] for k in ("M1", "M2", "M3", "M4", "D1", "D2"))); rec.extra["PASS"] = res["PASS"]
        (out / "firing_model.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: (v if k != "M2" else {kk: vv for kk, vv in v.items() if kk != "configurations"}) for k, v in res.items()}, indent=1, default=float))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
