"""Chapter 21 lab: EM, ECME and variational EM on the signed distances a voxel receives.

    python -W error -m labs.ch21.em RUNS_DIR [--smoke]

The one-dimensional data are the signed distances d (|d| <= T = 15 cm, Chapter 18's projective distance) that the
real returns give each 5 cm voxel. The walk offers no other repeated one-dimensional measurement: it has no reference
poses for its first 15 s and is never still for more than 2.8 s after that, so no beam sees the same point twice.
Region, returns and scoring are Chapter 20's at every sweep (k = 1), duplicates removed, all four squares; this module
calls Chapter 20's prepare() and job() unchanged and passes its estimator through the hook Chapter 20 uses for
Huber weights. Each voxel keeps its update count, so only the estimate of its distance changes between models.

Models, each voxel v with its own surface position mu_v:
 gauss   d ~ N(mu_v, sigma2): the maximum-likelihood mu_v is the mean of the voxel's distances, Chapter 18's fusion
 mix     d ~ pi N(mu_v, sigma2) + (1 - pi) U(-T, T), sigma = 2 cm (the manual's precision), pi shared: batch EM
 t       d ~ Student t(mu_v, sigma2, nu), scale sigma = 2 cm, nu shared: ECME. The mu step is closed form given
         the E-step weights; nu is set by Newton steps on the observed log-likelihood in log nu, each step halved
         until the log-likelihood does not fall (the step check)
 vb      the mix model with priors mu_v ~ N(0, 1 m^2), 1/sigma2 ~ Gamma(1e-3, 1e-3), pi ~ Beta(1, 1), fitted by
         mean-field variational EM, q(z) q(mu) q(tau) q(pi); the distance is the posterior mean of mu_v
 online  the mix model in one pass in sweep order: each sweep's E-step with the current parameters, its sufficient
         statistics added to the running sums (step size 1/t), then the M-step

Checks, written before the first run:
 K1 (known answer, synthetic) 100,000 distances from the mix model with pi 0.8, mu 13 mm, sigma 10 mm: EM recovers
    mu within 1 mm, sigma within 10 % and pi within 0.02; 100,000 from the t model with nu 4: ECME recovers nu
    within 1
 K2 (known answer, second implementation) gauss gives Chapter 18's fused distance in every voxel to 1e-9 m
 K3 (theory) the observed log-likelihood of EM and ECME and the bound of variational EM never fall between
    iterations by more than 1e-9 of their size, on the synthetic and the real data
 O1 (known answer) the online pass with pi held at 1 gives every voxel the mean of its distances to 1e-12 m
 A1 (accounting) the distances read for each square equal the sum of Chapter 18's update counts of its voxels
 R1 (reproduction) gauss gives Chapter 20's triangle count for every square
Measured, not checked: the coverage of the variational 95 % interval for mu on 1,000 synthetic voxels of 20
distances (prediction: below 95 %, the overconfidence of mean-field posteriors), and the Newton steps for nu without
the step check on the t synthetic data started at nu = 200 (how often the log-likelihood falls).
Answerability, before this module was written: Chapter 20's paired standard errors between two fusions of the same
returns in this region (Huber weights against the mean) were 0.0002 in precision and 0.0005 in recall, so
differences of 0.0006 and 0.0014 are detectable. Huber weights moved precision by less than 0.0001 and recall by
0.0034. Prediction, not a check: mix, t, vb and online each change precision and recall against gauss by less than
0.01.
History: the first smoke run estimated sigma as well, shared by all voxels. The likelihood then has no maximum: a
voxel can put one of its distances exactly on mu_v and give the rest to the uniform part, and the likelihood grows
without bound as sigma falls. EM, ECME and the online pass drove sigma to the floor of 0.001 mm (pi 0.49 to 0.87;
EM stopped at 300 iterations). Variational EM, with its priors, stayed at 26.5 mm. sigma is now fixed at the
manual's 2 cm for the maximum-likelihood models, and the collapse is kept as a measurement on the synthetic voxels
(free_sigma_em). The prior of mu_v was N(0, 0.1 m^2) on that run and pulled the distances toward the voxel centre by a
median of 3.5 mm; it is now N(0, 1 m^2). No check or criterion changed. Run stopped by hand after two squares.
K2 failed on the second smoke run: 7.45e-9 m against 1e-9 m, half a float32 step at 0.15 m. The distances were
stored as float32. They are now float64, and the third smoke run tests that this was the cause.
SMOKE (--smoke): Chapter 20's smoke sweeps and region, 200 resamples. Writes em.json.
"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.special import digamma, gammaln, polygamma
from recon3d.runrec import RunRecord
import labs.ch15.accumulate as A
import labs.ch16.surfaces as M
import labs.ch18.fusion as F
import labs.ch20.obs as O20

T = F.TRUNC; LOG2T = np.log(2 * T); S0 = 1.0; A0 = B0 = 1e-3; SIGMA = 0.02          # SIGMA: the manual's range precision
MAXIT, TOL, BLOCKS = 300, 1e-10, 64
POOL = ThreadPoolExecutor(int(os.environ.get("EM_THREADS", "8")))
MODELS = ("gauss", "mix", "t", "vb", "online")
INIT = dict(sigma=0.02, pi=0.9, nu=30.0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def seg(inv, x, nv):
    return np.bincount(inv, x, nv)


def gauss(inv, d, nv):
    W = np.bincount(inv, minlength=nv).astype(np.float64)
    return seg(inv, d, nv) / np.maximum(W, 1)


def monotone(v):
    v = np.asarray(v); return bool(len(v) < 2 or np.all(np.diff(v) >= -1e-9 * np.abs(v[1:])))


# ---------------------------------------------------------------- the E-step in parallel, voxel by voxel
class Seg:
    """The distances sorted by voxel (a stable sort, so each voxel keeps its order), cut into BLOCKS runs of whole
    voxels. Each block is summed voxel by voxel on its own thread; the blocks do not depend on the thread count, so
    the sums are the same on any machine."""
    def __init__(s, inv, d, nv):
        o = np.argsort(inv, kind="stable"); iv = inv[o]; s.x = d[o].astype(np.float64); s.n = len(d); s.nv = nv
        s.st = np.r_[0, np.nonzero(np.diff(iv))[0] + 1]; del o
        assert len(s.st) == nv and iv[0] == 0, "every voxel has at least one distance"
        s.cnt = np.diff(np.r_[s.st, s.n]); cuts = np.unique(np.linspace(0, nv, BLOCKS + 1).astype(np.int64))
        s.blocks = list(zip(cuts[:-1].tolist(), cuts[1:].tolist()))

    def run(s, f):
        """f(v0, v1, x, starts, counts) on every block; returns the results in block order."""
        def one(b):
            v0, v1 = b; a = s.st[v0]; e = s.st[v1] if v1 < s.nv else s.n
            return f(v0, v1, s.x[a:e], s.st[v0:v1] - a, s.cnt[v0:v1])
        return list(POOL.map(one, s.blocks))


def sums(out, v0, v1, st, *w):
    for o, x in zip(out, w):
        o[v0:v1] = np.add.reduceat(x, st)


# ---------------------------------------------------------------- batch EM, Gaussian + uniform
def em_mix(inv, d, nv, mu, sigma=INIT["sigma"], pi=INIT["pi"], free_sigma=True):
    S = Seg(inv, d, nv); mu = mu.copy(); ll = []; n = S.n; R = [np.empty(nv) for _ in range(3)]
    for it in range(MAXIT):
        c = np.log(pi) - 0.5 * np.log(2 * np.pi * sigma ** 2); lu = np.log1p(-pi) - LOG2T; s2 = sigma ** 2

        def f(v0, v1, x, st, cnt):
            lg = c - 0.5 * (x - np.repeat(mu[v0:v1], cnt)) ** 2 / s2; s = np.logaddexp(lg, lu); r = np.exp(lg - s); rx = r * x
            sums(R, v0, v1, st, r, rx, rx * x); return s.sum()
        ll.append(float(sum(S.run(f)))); R0, R1, R2 = R
        ok = R0 > 0; mu[ok] = R1[ok] / R0[ok]
        if free_sigma:
            sigma = np.sqrt(max((R2[ok] - R1[ok] ** 2 / R0[ok]).sum() / R0.sum(), 1e-12))
        pi = min(R0.sum() / n, 1 - 1e-12)
        if it and ll[-1] - ll[-2] < TOL * abs(ll[-1]):
            break
    return dict(mu=mu, sigma=float(sigma), pi=float(pi), ll=ll, iterations=it + 1)


# ---------------------------------------------------------------- ECME, Student t
def t_ll(S, mu, s2, nu, grad=False):
    c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi * s2)

    def f(v0, v1, x, st, cnt):
        q = (x - np.repeat(mu[v0:v1], cnt)) ** 2 / s2; lq = np.log1p(q / nu); L = -(nu + 1) / 2 * lq.sum()
        if not grad:
            return L, 0.0, 0.0                                            # d/dnu and d2/dnu2 of the log-likelihood below
        return L, (-0.5 * lq + (nu + 1) / 2 * q / (nu * (nu + q))).sum(), (q / (nu * (nu + q)) - (nu + 1) / 2 * q * (2 * nu + q) / (nu * (nu + q)) ** 2).sum()
    r = np.array(S.run(f)).sum(0); n = S.n
    L = c * n + r[0]
    if not grad:
        return float(L)
    g = (0.5 * digamma((nu + 1) / 2) - 0.5 * digamma(nu / 2) - 0.5 / nu) * n + r[1]
    h = (0.25 * polygamma(1, (nu + 1) / 2) - 0.25 * polygamma(1, nu / 2) + 0.5 / nu ** 2) * n + r[2]
    return float(L), float(g), float(h)


def nu_step(S, mu, s2, nu, check=True):
    """One Newton step in log nu on the observed log-likelihood; with the check, halved until it does not fall."""
    L0, g, h = t_ll(S, mu, s2, nu, grad=True)
    gl, hl = g * nu, h * nu * nu + g * nu                                # derivatives in log nu
    step = -gl / hl if hl < 0 else np.sign(gl) * 1.0
    halved = 0
    while True:
        new = float(np.clip(nu * np.exp(step), 0.05, 1e4)); L1 = t_ll(S, mu, s2, new)
        if not check or L1 >= L0 or halved >= 30:
            return new, L1, halved
        step /= 2; halved += 1


def ecme_t(inv, d, nv, mu, sigma=INIT["sigma"], nu=INIT["nu"], check=True, free_sigma=True):
    S = Seg(inv, d, nv); mu = mu.copy(); s2 = sigma ** 2; ll = [t_ll(S, mu, s2, nu)]; n = S.n; halved = 0; falls = 0
    R = [np.empty(nv) for _ in range(3)]
    for it in range(MAXIT):
        def f(v0, v1, x, st, cnt):
            w = (nu + 1) / (nu + (x - np.repeat(mu[v0:v1], cnt)) ** 2 / s2); wx = w * x
            sums(R, v0, v1, st, w, wx, wx * x)
        S.run(f); R0, R1, R2 = R
        ok = R0 > 0; mu[ok] = R1[ok] / R0[ok]
        if free_sigma:
            s2 = max((R2[ok] - R1[ok] ** 2 / R0[ok]).sum() / n, 1e-12)
        L_cm1 = t_ll(S, mu, s2, nu); nu, L, hv = nu_step(S, mu, s2, nu, check); halved += hv
        falls += int(L < L_cm1); ll += [L_cm1, L]
        if ll[-1] - ll[-3] < TOL * abs(ll[-1]):
            break
    return dict(mu=mu, sigma=float(np.sqrt(s2)), nu=float(nu), ll=ll, iterations=it + 1, halvings=halved, nu_falls=falls)


# ---------------------------------------------------------------- mean-field variational EM, Gaussian + uniform
def vb_mix(inv, d, nv, mu, sigma=INIT["sigma"], pi=INIT["pi"]):
    S = Seg(inv, d, nv); n = S.n; m = mu.copy(); s2v = np.full(nv, 1e-4); a, b = 1.0, sigma ** 2; al, be = 1 + pi * n, 1 + (1 - pi) * n
    bound = []; R = [np.empty(nv) for _ in range(3)]
    for it in range(MAXIT):
        Elp, El1p = digamma(al) - digamma(al + be), digamma(be) - digamma(al + be); Et, Elt = a / b, digamma(a) - np.log(b)
        c = Elp + 0.5 * Elt - 0.5 * np.log(2 * np.pi); lu = El1p - LOG2T

        def f(v0, v1, x, st, cnt):
            lg = c - 0.5 * Et * ((x - np.repeat(m[v0:v1], cnt)) ** 2 + np.repeat(s2v[v0:v1], cnt))
            s = np.logaddexp(lg, lu); r = np.exp(lg - s); q = np.exp(lu - s); rx = r * x
            sums(R, v0, v1, st, r, rx, rx * x); return -((r * (lg - s)).sum() + (q * (lu - s)).sum())
        H = float(sum(S.run(f))); R0, R1, R2 = R
        lam = 1 / S0 ** 2 + Et * R0; m = Et * R1 / lam; s2v = 1 / lam
        a = A0 + 0.5 * R0.sum(); b = B0 + 0.5 * (R2 - 2 * m * R1 + (m * m + s2v) * R0).sum(); N1 = R0.sum()
        al, be = 1 + N1, 1 + n - N1
        Elp, El1p = digamma(al) - digamma(al + be), digamma(be) - digamma(al + be); Et, Elt = a / b, digamma(a) - np.log(b)
        Q = N1 * (Elp + 0.5 * Elt - 0.5 * np.log(2 * np.pi)) - 0.5 * Et * (R2 - 2 * m * R1 + (m * m + s2v) * R0).sum() + (n - N1) * (El1p - LOG2T)
        Pm = (-0.5 * np.log(2 * np.pi * S0 ** 2) - (m * m + s2v) / (2 * S0 ** 2)).sum(); Pt = A0 * np.log(B0) - gammaln(A0) + (A0 - 1) * Elt - B0 * Et
        Hm = (0.5 * np.log(2 * np.pi * np.e * s2v)).sum(); Ht = a - np.log(b) + gammaln(a) + (1 - a) * digamma(a)
        Hp = gammaln(al) + gammaln(be) - gammaln(al + be) - (al - 1) * digamma(al) - (be - 1) * digamma(be) + (al + be - 2) * digamma(al + be)
        bound.append(float(Q + Pm + Pt + H + Hm + Ht + Hp))
        if it and bound[-1] - bound[-2] < TOL * abs(bound[-1]):
            break
    return dict(mu=m, sd=np.sqrt(s2v), sigma=float(np.sqrt(b / a)), pi=float(al / (al + be)), bound=bound, iterations=it + 1)


# ---------------------------------------------------------------- online, one pass in sweep order
def online_mix(inv, d, sw, nv, sigma=INIT["sigma"], pi=INIT["pi"], fix_pi=None, free_sigma=True):
    o = np.argsort(sw, kind="stable"); cuts = np.r_[0, np.nonzero(np.diff(sw[o]))[0] + 1, len(o)]
    S0_, S1_, S2_ = np.zeros(nv), np.zeros(nv), np.zeros(nv); mu = np.zeros(nv); Q = 0.0; N = 0
    pi = fix_pi if fix_pi is not None else pi
    for a, b in zip(cuts[:-1], cuts[1:]):
        idx = o[a:b]; i, x = inv[idx], d[idx].astype(np.float64); vs, j = np.unique(i, return_inverse=True)
        new = S0_[vs] == 0
        if new.any():
            mu[vs[new]] = (np.bincount(j, x, len(vs)) / np.bincount(j, minlength=len(vs)))[new]
        if fix_pi == 1:
            r = np.ones_like(x)
        else:
            lg = np.log(pi) - 0.5 * np.log(2 * np.pi * sigma ** 2) - 0.5 * (x - mu[i]) ** 2 / sigma ** 2; lu = np.log1p(-pi) - LOG2T
            mx = np.maximum(lg, lu); r = np.exp(lg - mx - np.log(np.exp(lg - mx) + np.exp(lu - mx)))
        old = S0_[vs] > 0; Q -= (S2_[vs][old] - S1_[vs][old] ** 2 / S0_[vs][old]).sum()
        S0_[vs] += np.bincount(j, r, len(vs)); S1_[vs] += np.bincount(j, r * x, len(vs)); S2_[vs] += np.bincount(j, r * x * x, len(vs)); N += len(x)
        ok = S0_[vs] > 0; mu[vs[ok]] = S1_[vs][ok] / S0_[vs][ok]; Q += (S2_[vs][ok] - S1_[vs][ok] ** 2 / S0_[vs][ok]).sum()
        if fix_pi is None:
            if free_sigma:
                sigma = np.sqrt(max(Q / S0_.sum(), 1e-12))
            pi = min(S0_.sum() / N, 1 - 1e-12)
    return dict(mu=mu, sigma=float(sigma), pi=float(pi), sweeps=len(cuts) - 1)


# ---------------------------------------------------------------- synthetic checks
def synthetic(rng):
    n = 100_000; z = rng.random(n) < 0.8
    d = np.where(z, rng.normal(0.013, 0.010, n), rng.uniform(-T, T, n)); inv = np.zeros(n, np.int64)
    e = em_mix(inv, d, 1, np.array([d.mean()]))
    k1m = dict(mu_mm=1e3 * float(e["mu"][0]), sigma_mm=1e3 * e["sigma"], pi=e["pi"], iterations=e["iterations"], monotone=monotone(e["ll"]))
    dt = 0.013 + 0.010 * rng.standard_t(4, n); tt = ecme_t(inv, dt, 1, np.array([dt.mean()]))
    k1t = dict(mu_mm=1e3 * float(tt["mu"][0]), sigma_mm=1e3 * tt["sigma"], nu=tt["nu"], iterations=tt["iterations"], halvings=tt["halvings"], monotone=monotone(tt["ll"]))
    un = ecme_t(inv, dt, 1, np.array([dt.mean()]), nu=200.0, check=False); ck = ecme_t(inv, dt, 1, np.array([dt.mean()]), nu=200.0, check=True)
    nocheck = dict(start_nu=200.0, falls_without_check=un["nu_falls"], monotone_without_check=monotone(un["ll"]), nu_without=un["nu"],
                   falls_with_check=ck["nu_falls"], halvings_with_check=ck["halvings"], nu_with=ck["nu"], monotone_with_check=monotone(ck["ll"]))
    nvx, per = 1000, 20; muv = rng.uniform(-0.05, 0.05, nvx); inv2 = np.repeat(np.arange(nvx), per); z2 = rng.random(nvx * per) < 0.8
    d2 = np.where(z2, muv[inv2] + rng.normal(0, 0.010, nvx * per), rng.uniform(-T, T, nvx * per))
    v = vb_mix(inv2, d2, nvx, gauss(inv2, d2, nvx)); cover = float(np.mean(np.abs(v["mu"] - muv) <= 1.96 * v["sd"]))
    e2 = em_mix(inv2, d2, nvx, gauss(inv2, d2, nvx), sigma=SIGMA, free_sigma=False)
    fr = em_mix(inv2, d2, nvx, gauss(inv2, d2, nvx))                      # sigma free: the likelihood has no maximum
    k4 = dict(voxels=nvx, per_voxel=per, coverage=cover, median_sd_mm=1e3 * float(np.median(v["sd"])),
              rms_error_mm=1e3 * float(np.sqrt(np.mean((v["mu"] - muv) ** 2))), rms_error_em_mm=1e3 * float(np.sqrt(np.mean((e2["mu"] - muv) ** 2))),
              vb_monotone=monotone(v["bound"]), iterations=v["iterations"], vb_sigma_mm=1e3 * v["sigma"], vb_pi=v["pi"],
              free_sigma_em=dict(sigma_mm=1e3 * fr["sigma"], pi=fr["pi"], iterations=fr["iterations"], final_ll=fr["ll"][-1]))
    K1 = dict(mix=k1m, t=k1t, PASS=bool(abs(k1m["mu_mm"] - 13) <= 1 and abs(k1m["sigma_mm"] - 10) <= 1 and abs(k1m["pi"] - 0.8) <= 0.02 and abs(k1t["nu"] - 4) <= 1))
    return K1, k4, nocheck, dict(em=k1m["monotone"], ecme=k1t["monotone"], vb=k4["vb_monotone"])


# ---------------------------------------------------------------- real data: one square's distances
CACHE = {}


def distances(Ob, Pb, lo_k, hi_k):
    """Packed voxel keys (sorted), voxel index, distance (float64) and sweep of every update in the box, as huber_fuse."""
    key_ = (tuple(lo_k), tuple(hi_k))
    if key_ in CACHE:
        return CACHE[key_]
    CACHE.clear()
    sq = tuple(int(x) for x in np.round((np.asarray(lo_k) + 1) * F.V / M.TILE)); rows = row_index(sq)
    assert len(rows) == len(Pb)
    pk, dd, ss = [], [], []
    for c0 in range(0, len(Pb), 500_000):
        k, dv, r = F.updates(Ob[c0:c0 + 500_000], Pb[c0:c0 + 500_000], "proj")
        m = np.all((k[:, :2] >= lo_k) & (k[:, :2] < hi_k), 1)
        pk.append(A.pack(k[m])); dd.append(dv[m].astype(np.float64)); ss.append(O20.G["s"][rows[c0 + r[m]]].astype(np.int32))
    pk = np.concatenate(pk); u, inv = np.unique(pk, return_inverse=True); del pk
    CACHE[key_] = (u, inv.ravel().astype(np.int64), np.concatenate(dd), np.concatenate(ss)); return CACHE[key_]


def row_index(sq):
    m = O20.rows_for("real", 1, 0); ins = O20.in_square(sq)
    return np.r_[np.nonzero(m & ins)[0], np.nonzero(m & ~ins & O20.in_square(sq, F.HALO))[0]]


STATS = {}


def fuse_with(model):
    def f(Ob, Pb, lo_k, hi_k):
        u, inv, d, sw = distances(Ob, Pb, lo_k, hi_k); nv = len(u); W = np.bincount(inv, minlength=nv).astype(np.float64)
        g = gauss(inv, d.astype(np.float64), nv); st = dict(updates=int(len(d)), voxels=int(nv)); t0 = time.time()
        if model == "gauss":
            key, D, W18, _ = F.fuse(Ob, Pb, "proj", lo_k, hi_k)
            st.update(K2_max_m=float(np.abs(D - g).max()) if np.array_equal(key, u) else float("inf"), keys_equal=bool(np.array_equal(key, u)),
                      A1=bool(int(W18.sum()) == len(d)), chapter18_updates=int(W18.sum()))
            o1 = online_mix(inv, d, sw, nv, fix_pi=1); st.update(O1_max_m=float(np.abs(o1["mu"] - g).max())); mu = g
        elif model == "mix":
            r = em_mix(inv, d, nv, g, sigma=SIGMA, free_sigma=False); mu = r["mu"]; st.update(sigma_mm=1e3 * r["sigma"], pi=r["pi"], iterations=r["iterations"], monotone=monotone(r["ll"]))
        elif model == "t":
            r = ecme_t(inv, d, nv, g, sigma=SIGMA, free_sigma=False); mu = r["mu"]; st.update(sigma_mm=1e3 * r["sigma"], nu=r["nu"], iterations=r["iterations"], halvings=r["halvings"], monotone=monotone(r["ll"]))
        elif model == "vb":
            r = vb_mix(inv, d, nv, g); mu = r["mu"]; st.update(sigma_mm=1e3 * r["sigma"], pi=r["pi"], iterations=r["iterations"], monotone=monotone(r["bound"]),
                                                               median_sd_mm=1e3 * float(np.median(r["sd"])))
        else:
            r = online_mix(inv, d, sw, nv, sigma=SIGMA, free_sigma=False); mu = r["mu"]; st.update(sigma_mm=1e3 * r["sigma"], pi=r["pi"], sweeps=r["sweeps"])
        st.update(seconds=round(time.time() - t0, 1), median_shift_mm=1e3 * float(np.median(np.abs(mu - g))), p99_shift_mm=1e3 * float(np.quantile(np.abs(mu - g), 0.99)))
        STATS[model, tuple(lo_k)] = st; log(model, st)
        return u, mu, W
    return f


def main(runs, smoke):
    tag_ = "smoke" if smoke else "full"; root20 = Path(runs) / "ch20/obs"; out20 = root20 / tag_
    out = Path(runs) / "ch21/em" / tag_; out.mkdir(parents=True, exist_ok=True)
    nb = 200 if smoke else 2000; A.init(); M.init(out20)
    r18 = Path(runs) / f"ch18/fusion/{tag_}/fusion.json"
    r18 = r18 if r18.exists() else Path(__file__).resolve().parents[2] / f"results/ch18/fusion/{tag_}/fusion.json"
    ref18 = json.loads(r18.read_text())
    with RunRecord(out, dict(smoke=smoke, models=MODELS, trunc_m=T, prior_sd_m=S0, gamma=[A0, B0], init=INIT, maxit=MAXIT, tol=TOL, resamples=nb),
                   [O20.S.tls_path("kb04"), out20 / "export.json"]) as rec:
        K1, K4, nocheck, mono_syn = synthetic(np.random.default_rng(2100)); log("K1", K1); log("K4", K4); log("nocheck", nocheck)
        sqs, *_ = O20.prepare(root20, out20, smoke, np.random.default_rng(2000), ref18)
        for k in ("noise", "t", "zsensor", "keyf", "cntok"):
            O20.G.pop(k, None)
        runs_ = {}; hook = O20.huber_fuse
        for sq in sqs:
            for model in MODELS:
                O20.huber_fuse = fuse_with(model)
                r = O20.job((("real", "huber", 1, 0), sq, False)); runs_.setdefault(model, []).append(r)
                log("job", model, sq, r["triangles"], r["seconds"])
        O20.huber_fuse = hook; CACHE.clear()
        s = O20.summarise({m: v for m, v in runs_.items()}, nb, np.random.default_rng(2101))
        tri18 = {tuple(t["tile"]): t["proj"]["triangles"] for t in ref18["tiles"]}
        res = dict(K1=K1)
        gst = [STATS["gauss", k] for k in sorted(k for m_, k in STATS if m_ == "gauss")]
        res["K2"] = dict(max_m=max(x["K2_max_m"] for x in gst), PASS=bool(all(x["keys_equal"] for x in gst) and max(x["K2_max_m"] for x in gst) <= 1e-9))
        mono_real = {m: all(STATS[m, k]["monotone"] for m_, k in STATS if m_ == m) for m in ("mix", "t", "vb")}
        res["K3"] = dict(synthetic=mono_syn, real=mono_real, PASS=bool(all(mono_syn.values()) and all(mono_real.values())))
        res["O1"] = dict(max_m=max(x["O1_max_m"] for x in gst), PASS=bool(max(x["O1_max_m"] for x in gst) <= 1e-12))
        res["A1"] = dict(updates=sum(x["updates"] for x in gst), chapter18=sum(x["chapter18_updates"] for x in gst), PASS=bool(all(x["A1"] for x in gst)))
        base = {tuple(r["square"]): r["triangles"] for r in runs_["gauss"]}
        res["R1"] = dict(ours={str(q): base[q] for q in sqs}, chapter18={str(q): tri18.get(q) for q in sqs}, PASS=bool(all(base[q] == tri18.get(q) for q in sqs)))
        res["coverage"] = K4; res["nu_without_check"] = nocheck
        res["models"] = {m: dict(precision=s[m]["precision"], recall=s[m]["recall"], median_mm=s[m]["median_mm"], triangles=s[m]["triangles"],
                                 d_precision=float(s[m]["precision"] - s["gauss"]["precision"]), se_precision=float(np.std(s[m]["_bp"] - s["gauss"]["_bp"], ddof=1)),
                                 d_recall=float(s[m]["recall"] - s["gauss"]["recall"]), se_recall=float(np.std(s[m]["_br"] - s["gauss"]["_br"], ddof=1)),
                                 d_median_mm=float(s[m]["median_mm"] - s["gauss"]["median_mm"]), se_median_mm=float(np.std(s[m]["_bm"] - s["gauss"]["_bm"], ddof=1)),
                                 squares={str(k[1]): STATS[m, k[1]] for k in STATS if k[0] == m}) for m in MODELS}
        res["PASS"] = bool(all(res[c]["PASS"] for c in ("K1", "K2", "K3", "O1", "A1", "R1"))); rec.extra["PASS"] = res["PASS"]
        (out / "em.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps({k: res[k] for k in ("K1", "K2", "K3", "O1", "A1", "PASS")}, default=float))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
