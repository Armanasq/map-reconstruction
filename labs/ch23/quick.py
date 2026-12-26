"""The E-pass of fast.py without its Python part: the crossings are compiled too, and threads share one process.

    python -W error -m labs.ch23.quick                compares it with fast.py and prints the times

fast.py compiles the sums of a firing, but finds the crossings of all firings with batch.crossings, a Python loop, and
sends every result through a process pool. relocate() and the element blocks need thousands of passes that touch a few
hundred firings each, so nearly all of their time went there. CH23_ENGINE=quick makes batch.py use this module.

An element is found by the cell in which a sub-ray meets the plane at offset 0, so the firings that can ever reach it are
the same for every offset. One list per element, made once, therefore serves all trials of an element, and one colouring
serves the whole fit: elements of a colour share no firing on these lists and are tried at the same time.

Check, written before the first run:
 Q1 (consistency with fast.py, not proof that either is right) on the small scene, at the initial, at the true and at
    randomly moved parameters: the incidence is the same element for element, and every sum of a pass, with gradients,
    without them and on a subset of the firings, is equal bit for bit
 Q1b (added with the shortcut below, before it ran) a pass without gradients leaves out the existence patterns whose weight
    is below 1e-18; the bound of every firing then agrees to 1e-12 relative, and the bound of all of them too. Q1 stays in
    force for the passes with gradients and for the incidence
 Q2 (written before the element trials ran) after a block of element steps and after both searches, the running sum of the
    firings' terms equals a full pass at the new parameters to 1e-10 relative, no element's own sum fell, and a pass with
    gradients that leaves out the patterns below 1e-18 agrees with the full one to 1e-9 relative in g, B, X and L.
    (The searches first ran on all elements, from random existence, and were stopped after 14 minutes without a result, and
    again after 8 and 10 minutes from milder starts. They now run on 5 % of the elements, drawn at random, from the truth
    with offsets moved by 2 cm and existence within 1e-6 of 0 or 1, where a fit is after its first existence steps.)
"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
from labs.ch23 import batch as B, fast as F

K, MMAX = B.K, B.MMAX


@njit(nogil=True, cache=True)
def _cross(o, u, U, d, P0, E1, E2, N, n1, n2, off, st, js, msk, s, r, dd, cs):
    """batch.crossings as flat arrays; returns the number of crossings, or -1 if the arrays are too short."""
    nP = len(n1); V = B.V; q = 0; cap = len(js)
    J = np.empty(nP * K, np.int64); M = np.empty((nP * K, K), np.bool_); S = np.empty((nP * K, K)); I = np.empty((nP * K, K))
    R = np.empty(nP * K); Dm = np.empty(nP * K); C = np.empty(nP * K)
    for f in range(len(o)):
        m = 0
        for i in range(nP):
            n = N[i]; h = P0[i, 0] * n[0] + P0[i, 1] * n[1] + P0[i, 2] * n[2] - (o[f, 0] * n[0] + o[f, 1] * n[1] + o[f, 2] * n[2])
            m0 = m
            for k in range(K):
                den = U[f, k, 0] * n[0] + U[f, k, 1] * n[1] + U[f, k, 2] * n[2]
                if den == 0.0:
                    continue
                s0 = h / den
                if not (s0 > B.RMIN and s0 < B.RMAX):
                    continue
                a = 0.0; b = 0.0
                for x in range(3):
                    p = o[f, x] + s0 * U[f, k, x] - P0[i, x]; a += p * E1[i, x]; b += p * E2[i, x]
                a = np.floor(a / V); b = np.floor(b / V)
                if not (a >= 0 and a < n1[i] and b >= 0 and b < n2[i]):
                    continue
                j = off[i] + int(a) * n2[i] + int(b); s1 = s0 + d[j] / den; a2 = 0.0; b2 = 0.0
                for x in range(3):
                    p = o[f, x] + s1 * U[f, k, x] - P0[i, x] - d[j] * n[x]; a2 += p * E1[i, x]; b2 += p * E2[i, x]
                if np.floor(a2 / V) != a or np.floor(b2 / V) != b or not s1 > B.RMIN:
                    continue
                e = m0
                while e < m and J[e] != j:
                    e += 1
                if e == m:
                    J[m] = j; M[m] = False; S[m] = 0.0; I[m] = 0.0; m += 1
                    C[e] = abs(u[f, 0] * n[0] + u[f, 1] * n[1] + u[f, 2] * n[2])
                M[e, k] = True; S[e, k] = s1; I[e, k] = 1.0 / den
        if q + m > cap:
            return -1
        for e in range(m):
            c = 0; a = 0.0; b = 0.0
            for k in range(K):
                if M[e, k]:
                    a += S[e, k]; b += I[e, k]; c += 1
            R[e] = a / c; Dm[e] = b / c
        for e in range(m):                                               # stable order by mean range
            at = 0
            for x in range(m):
                at += R[x] < R[e] or (R[x] == R[e] and x < e)
            js[q + at] = J[e]; msk[q + at] = M[e]; s[q + at] = S[e]; r[q + at] = R[e]; dd[q + at] = Dm[e]; cs[q + at] = C[e]
        q += m; st[f + 1] = q
    return q


@njit(nogil=True, cache=True)
def _flag(st, js, sel, fl):
    for f in range(len(st) - 1):
        for x in range(st[f], st[f + 1]):
            fl[f] |= sel[js[x]]


@njit(nogil=True, cache=True)
def _weights(st, js, eps, lp, logp):
    for f in range(len(st) - 1):
        m = st[f + 1] - st[f]
        for z in range(lp[f + 1] - lp[f]):
            q = 1.0
            for e in range(m):
                x = eps[js[st[f] + e]]; q *= x if (z >> e) & 1 else 1 - x
            if q < 1e-18:
                logp[lp[f] + z] = np.nan


@njit(nogil=True, cache=True)
def _bounds(st, js, msk, s, r, dd, cs, oc, o1, o2, lb, lt, eps, gl, Lf):
    """Per-firing terms of the bound, without gradients and without the patterns that q(z) rules out."""
    Gz = np.zeros((1, 1)); Ez = np.zeros((1, 1)); Xz = np.zeros((1, 1)); lp = np.zeros(1 << MMAX); w = np.zeros(1 << MMAX)
    for f in range(len(st) - 1):
        a, b = st[f], st[f + 1]; m = b - a
        if m > MMAX:
            Lf[f] = 0.0; continue
        for z in range(1 << m):
            q = 1.0
            for e in range(m):
                q *= eps[js[a + e]] if (z >> e) & 1 else 1 - eps[js[a + e]]
            w[z] = q; lp[z] = 0.0 if q >= 1e-18 else np.nan
        F.firing_nb(m, js[a:b], msk[a:b], s[a:b], r[a:b], dd[a:b], cs[a:b], oc[f], o1[f], o2[f], lb, lt, gl, False, lp, Gz, Ez, Xz)
        x = 0.0
        for z in range(1 << m):
            if w[z] >= 1e-18:
                x += w[z] * lp[z]
        Lf[f] = x


@njit(nogil=True, cache=True)
def _value(o, u, U, oc, o1, o2, d, lb, lt, eps, gl, geo, w):
    """Sum of the bound's terms over a few firings, written one by one to w[0]."""
    Lf, st, js, msk, s, r, dd, cs = w
    q = _cross(o, u, U, d, *geo, st, js, msk, s, r, dd, cs); n = len(o)
    if q < 0:
        return np.nan
    _bounds(st[:n + 1], js, msk, s, r, dd, cs, oc, o1, o2, lb, lt, eps, gl, Lf[:n]); return Lf[:n].sum()


def _work(n):
    m = 32 * n                                                              # 8 planes x 4 sub-rays: never too short
    return np.zeros(n), np.zeros(n + 1, np.int64), np.empty(m, np.int64), np.empty((m, K), np.bool_), np.empty((m, K)), np.empty(m), np.empty(m), np.empty(m)


@njit(nogil=True, cache=True)
def _steps(els, st, cand, o, u, U, oc, o1, o2, d, lb, lt, eps, gl, geo, w, D, nh, Lf, acc):
    """Block step with acceptance per element: the first of the lengths 1, 1/2, ... 1/2^nh at which the element's own sum
    does not fall. D (nE, 3) holds the full steps in d, ln beta, logit t."""
    for j in els:
        f = cand[st[j]:st[j + 1]]; x = (o[f], u[f], U[f], oc[f], o1[f], o2[f]); base = Lf[f].sum(); a, b, c = d[j], lb[j], lt[j]; k = 1.0
        for h in range(nh + 1):
            d[j] = a + k * D[j, 0]; lb[j] = b + k * D[j, 1]; lt[j] = c + k * D[j, 2]
            if _value(*x, d, lb, lt, eps, gl, geo, w) >= base:
                acc[j] = True; Lf[f] = w[0][:len(f)]; break
            k /= 2
        else:
            d[j] = a; lb[j] = b; lt[j] = c


@njit(nogil=True, cache=True)
def _H(q):
    a = min(max(q, 1e-300), 1.0); return np.log(0.5) - a * np.log(a) - (1 - q) * np.log(max(1 - q, 1e-300))


@njit(nogil=True, cache=True)
def _search(els, st, cand, o, u, U, oc, o1, o2, d, lb, lt, eps, gl, geo, w, grids, fine, Lf, acc):
    """batch.relocate for the elements els: wide (fine False) or near the present place."""
    dg, lbd, lbg, ltg, g1, g2, flb, flt = grids
    for j in els:
        f = cand[st[j]:st[j + 1]]; x = (o[f], u[f], U[f], oc[f], o1[f], o2[f]); base = Lf[f].sum(); old = (d[j], lb[j], lt[j], eps[j]); best = 1e-6; B = old; H0 = _H(eps[j])
        for stage in range(3):
            at = B
            if fine:
                n = len(g1) if stage == 0 else len(g2) if stage == 1 else len(flb) * len(flt)
            else:
                n = len(dg) * (len(lbd) + 1) if stage == 0 else len(lbg) * len(ltg) if stage == 1 else 0
            for i in range(n):
                if fine:
                    t = (at[0] + (g1[i] if stage == 0 else g2[i]), old[1], old[2], old[3]) if stage < 2 else (at[0], old[1] + flb[i // len(flt)], old[2] + flt[i % len(flt)], old[3])
                elif stage == 0:
                    k = i % (len(lbd) + 1); t = (dg[i // (len(lbd) + 1)], old[1] if k == 0 else lbd[k - 1], old[2], 1 - 1e-6)
                else:
                    t = (at[0], lbg[i // len(ltg)], ltg[i % len(ltg)], 1 - 1e-6)
                d[j], lb[j], lt[j], eps[j] = t
                gain = _value(*x, d, lb, lt, eps, gl, geo, w) - base + _H(eps[j]) - H0
                if gain > best:
                    best = gain; B = t
        d[j], lb[j], lt[j], eps[j] = B
        if best > 1e-6:
            _value(*x, d, lb, lt, eps, gl, geo, w); Lf[f] = w[0][:len(f)]; acc[j] = True


_nb = njit(nogil=True, cache=True)(lambda *a: F.chunk_nb(*a))
_C = {}


def _scene():
    """Arrays of the scene and of the firings in batch.G, made once."""
    G = B.G
    if _C.get("key") is not G["obs"]:
        P = G["P"]; g = lambda k, t=float: np.array([p[k] for p in P], t)
        _C.update(key=G["obs"], geo=(g("P0"), g("e1"), g("e2"), g("n"), g("n1", np.int64), g("n2", np.int64), np.asarray(G["off"], np.int64)),
                  o=np.ascontiguousarray(G["o"]), u=np.ascontiguousarray(G["u"]), U=np.ascontiguousarray(B.subrays(G["u"])),
                  oc=np.array([x[0] for x in G["obs"]], np.int64), o1=np.array([x[1] for x in G["obs"]], float), o2=np.array([x[2] for x in G["obs"]], float))
    return _C


def cross(a, b, d):
    """st, js, msk, s, r, dr/dd, cos of the firings a:b, as fast.flatten(batch.crossings(...)) gives them."""
    c = _scene(); n = b - a; cap = 4 * n + 64
    while True:
        st = np.zeros(n + 1, np.int64); A = (np.empty(cap, np.int64), np.empty((cap, K), np.bool_), np.empty((cap, K)), np.empty(cap), np.empty(cap), np.empty(cap))
        q = _cross(c["o"][a:b], c["u"][a:b], c["U"][a:b], d, *c["geo"], st, *A)
        if q >= 0:
            return (st, *(x[:q] for x in A))
        cap *= 2


def _run(a, b, th, eps, want, sel=None, fsel=None):
    c = _scene(); nE = len(th["d"]); st, js, msk, s, r, dd, cs = cross(a, b, th["d"]); n = np.diff(st); idx = None
    X_ = (js, msk, s, r, dd, cs); jsf = js; ob = tuple(c[k][a:b] for k in ("oc", "o1", "o2")); st2, n2 = st, n
    if sel is not None:
        fl = fsel[a:b].copy(); _flag(st, js, sel, fl); idx = np.nonzero(fl)[0]; take = np.repeat(fl, n)
        X_ = tuple(x[take] for x in X_); ob = tuple(x[idx] for x in ob); n2 = n[idx]; st2 = np.concatenate([[0], np.cumsum(n2)])
    gl = np.array([th[k] for k in ("kap", "off", "cinc", "sig", "pf", "pc")], float)
    if not want:
        Lf = np.zeros(len(n2)); _bounds(st2, *X_, *ob, th["lb"], th["lt"], eps, gl, Lf)
        if sel is None:
            return dict(L=Lf.sum(), Lf=Lf, cnt=n, jsf=jsf)
        full = np.full(len(n), np.nan); full[idx] = Lf
        return dict(Lf=full, cnt=n, jsf=jsf)
    nz = np.where(n2 <= MMAX, 1 << np.minimum(n2, 62), 0); lp = np.concatenate([[0], np.cumsum(nz)]); logp = np.zeros(int(lp[-1]))
    if want == "lean":                                                       # no tables: patterns below 1e-18 are left out
        _weights(st2, X_[0], eps, lp, logp)
    g = np.zeros((nE, 3)); Bm = np.zeros((nE, 3, 3)); gg = np.zeros(3); Bg = np.zeros((3, 3)); sc = np.zeros(7); X = np.zeros((3, 3)); Xy = np.zeros(3)
    reach = np.zeros(nE, np.int64); Lf = np.zeros(len(n2))
    _nb(st2, *X_, *ob, th["lb"], th["lt"], eps, gl, bool(want), nE, logp, lp, g, Bm, gg, Bg, sc, X, Xy, reach, Lf)
    J = X_[0]
    return dict(L=sc[0], skipped=int(sc[6]), tables=None if want == "lean" else [(J[st[f]:st[f + 1]], logp[lp[f]:lp[f + 1]][F.PERM[n[f]]]) for f in range(len(n)) if n[f] <= MMAX],
                g=g, B=Bm, gg=gg, Bg=Bg, fg=sc[1], cl=sc[2], n=int(sc[3]), X=X, Xy=Xy, yy=sc[4], sw=sc[5], reach=reach, Lf=Lf, cnt=n, jsf=jsf)


def _lists():
    """Per element the firings that can reach it at any offset, and the elements of each colour."""
    c = _scene()
    if "cand" not in c:
        nE = int(B.G["off"][-1]); n = len(c["o"]); P = c["geo"]; J, FI = [], []
        for i in range(len(P[4])):                                           # sub-ray, plane at offset 0 -> cell
            den = c["U"] @ P[3][i]; h = (P[0][i] @ P[3][i] - c["o"] @ P[3][i])[:, None]; s = np.divide(h, den, out=np.full(den.shape, -1.0), where=den != 0)
            ok = (s > B.RMIN) & (s < B.RMAX); f, k = np.nonzero(ok); p = c["o"][f] + s[f, k][:, None] * c["U"][f, k] - P[0][i]
            a, b = np.floor(p @ P[1][i] / B.V).astype(np.int64), np.floor(p @ P[2][i] / B.V).astype(np.int64); g = (a >= 0) & (a < P[4][i]) & (b >= 0) & (b < P[5][i])
            J.append(P[6][i] + a[g] * P[5][i] + b[g]); FI.append(f[g])
        q = np.unique(np.concatenate(J) * n + np.concatenate(FI)); j, f = q // n, q % n; col = B.colours(j, f, nE)
        c.update(cand=(np.concatenate([[0], np.cumsum(np.bincount(j, minlength=nE))]), f.astype(np.int64)), groups=[np.nonzero((col == k) & (np.bincount(j, minlength=nE) > 0))[0] for k in range(int(col.max()) + 1)])
    return c


def _elements(pool, fn, th, eps, Lf, only, *a):
    """fn over all elements (or those marked in only), one colour after the other, the elements of a colour in parallel."""
    c = _lists(); st, cand = c["cand"]; gl = np.array([th[k] for k in ("kap", "off", "cinc", "sig", "pf", "pc")], float); W = pool._max_workers
    d, lb, lt, eps, Lf = th["d"].copy(), th["lb"].copy(), th["lt"].copy(), eps.copy(), Lf.copy(); acc = np.zeros(len(d), bool); n = np.diff(st); w = c.setdefault("work", {}); size = int(n.max())
    for g in c["groups"]:
        g = g if only is None else g[only[g]]; g = g[np.argsort(-n[g], kind="stable")]; parts = [g[i::W] for i in range(W) if len(g[i::W])]
        list(pool.map(lambda i: fn(parts[i], st, cand, c["o"], c["u"], c["U"], c["oc"], c["o1"], c["o2"], d, lb, lt, eps, gl, c["geo"], w.setdefault(i, None) or w.update({i: _work(size)}) or w[i], *a, Lf, acc), range(len(parts))))
    return dict(th, d=d, lb=lb, lt=lt), eps, Lf, acc


def block(pool, th, eps, S, prop, nh):
    """Element steps from th towards prop. Returns th, the firings' terms and which elements moved."""
    D = np.stack([prop[k] - th[k] for k in ("d", "lb", "lt")], 1); t, _, Lf, acc = _elements(pool, _steps, th, eps, S["Lf"], None, D, nh); return t, Lf, acc, D.any(1)


def search(pool, th, eps, S, fine, only=None):
    G_ = tuple(np.asarray(x, float) for x in (B.D_GRID, np.log([0.3, 0.05, 0.003]), B.LB_GRID, B._logit(B.T_GRID), *B.FINE_D, B.FINE_LB, B.FINE_LT)); return _elements(pool, _search, th, eps, S["Lf"], only, G_, fine)


def _map(pool, n, nchunk, *a):
    cuts = np.linspace(0, n, nchunk + 1).astype(int); _scene()
    return list(pool.map(lambda c: _run(c[0], c[1], *a), zip(cuts[:-1], cuts[1:])))


def epass(pool, th, eps, want, nchunk):
    R = _map(pool, len(B.G["obs"]), nchunk, th, eps, want)
    return {k: np.concatenate([r[k] for r in R]) if k in ("Lf", "cnt", "jsf") else (None if want == "lean" else [t for r in R for t in r["tables"]]) if k == "tables" else sum(r[k] for r in R) for k in R[0]}


def epass_sub(pool, th, eps, sel, fsel, nchunk):
    R = _map(pool, len(B.G["obs"]), nchunk, th, eps, False, sel, fsel)
    return {k: np.concatenate([r[k] for r in R]) for k in ("Lf", "cnt", "jsf")}


def subset(idx, th, eps):
    """The bound over the firings idx, prior and entropy left out (batch._subset)."""
    n = len(B.G["obs"]); f = np.zeros(n, bool); f[idx] = True
    return float(np.nansum(_run(0, n, th, eps, False, np.zeros(len(th["d"]), bool), f)["Lf"]))


def small_scene(seed=2300, smoke=True):
    """The scene, its events and the true parameters, drawn as batch.main draws them; batch.G is filled."""
    rng = np.random.default_rng(seed); P, off, tr, pl = B.scene(rng); o, u = B.firings(smoke); B._init(P, off, pl, o, u, None)
    th = dict(d=tr["d"], lb=tr["lb"], lt=tr["lt"], **B.TRUTH); obs = B.simulate(o, u, th, tr["z"], rng); B._init(P, off, pl, o, u, obs)
    return P, tr, pl, th, obs


def main():
    P, tr, pl, th, obs = small_scene(); nE = len(tr["d"]); rng = np.random.default_rng(1); ok = True; n = len(obs)
    th0 = dict(d=np.zeros(nE), lb=np.full(nE, np.log(0.2)), lt=np.zeros(nE), **B.INIT)
    mv = dict(th, d=rng.normal(0, 0.05, nE), lb=rng.normal(-2, 1, nE), lt=rng.normal(0, 2, nE))
    with ThreadPoolExecutor(8) as pool:
        epass(pool, th0, np.full(nE, 0.9), True, 8)                        # compile
        for name, t, eps in (("initial", th0, np.full(nE, 0.9)), ("truth", th, np.where(tr["z"], 0.99, 0.01)), ("truth, sure", th, tr["z"].astype(float)), ("moved", mv, rng.random(nE))):
            for want in (False, True):
                cuts = np.linspace(0, n, 65).astype(int); t0 = time.time(); R = [F.chunk(a, b, t, eps, want) for a, b in zip(cuts[:-1], cuts[1:])]; t1 = time.time()
                S = epass(pool, t, eps, want, 64); t2 = time.time()
                near = float(np.max(np.abs(np.concatenate([r["Lf"] for r in R]) - S["Lf"]) / np.maximum(np.abs(S["Lf"]), 1))); same = near <= 1e-12
                same &= all(np.array_equal(np.concatenate([r[k] for r in R]), S[k]) for k in ("cnt", "jsf"))
                same &= bool(abs(sum(r["L"] for r in R) - S["L"]) <= 1e-12 * abs(S["L"]))
                same &= not want or all(np.array_equal(sum(r[k] for r in R), S[k]) for k in ("L", "skipped", "g", "B", "gg", "Bg", "fg", "cl", "n", "X", "Xy", "yy", "sw", "reach"))
                same &= not want or np.array_equal(np.concatenate([r["Lf"] for r in R]), S["Lf"])
                same &= not want or all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip([x for r in R for x in r["tables"]], S["tables"]))
                ok &= same; print(f"Q1 {name} gradients={want}: same {same}; fast.py on one core {t1 - t0:.2f} s, here on 8 threads {t2 - t1:.2f} s")
            sel = rng.random(nE) < 0.02; fs = rng.random(n) < 0.01; a = [F.chunk(a, b, t, eps, False, None, None, sel, fs) for a, b in zip(cuts[:-1], cuts[1:])]
            t1 = time.time(); S = epass_sub(pool, t, eps, sel, fs, 64); t2 = time.time()
            same = all(np.array_equal(np.concatenate([r[k] for r in a]), S[k]) for k in ("cnt", "jsf")); L0 = np.concatenate([r["Lf"] for r in a])
            same &= bool(np.allclose(L0, S["Lf"], rtol=1e-12, atol=1e-12, equal_nan=True)); ok &= same
            print(f"Q1 {name} subset: same {same}, {t2 - t1:.3f} s")
        eps = np.where(rng.random(nE) < 0.5, np.where(tr["z"], 0.99, 0.01), tr["z"]); S = epass(pool, mv, eps, True, 64); A = epass(pool, mv, eps, "lean", 64)
        far = {k: float(np.max(np.abs(np.asarray(S[k]) - A[k])) / np.max(np.abs(S[k]))) for k in ("L", "g", "B", "X", "Xy", "gg")}; same = max(far.values()) <= 1e-9; ok &= same; print("Q2 lean pass", same, far)
        _lists(); own = lambda Lf: np.add.reduceat(Lf[_C["cand"][1]], _C["cand"][0][:-1][np.diff(_C["cand"][0]) > 0]).sum()
        mv = dict(th, d=th["d"] + rng.normal(0, 0.02, nE)); eps = np.where(tr["z"], 1 - 1e-6, 1e-6); S = epass(pool, mv, eps, True, 64)
        prop = dict(mv, d=mv["d"] + rng.normal(0, 0.01, nE), lb=mv["lb"] + rng.normal(0, 0.3, nE)); H0 = B.prior_entropy(eps); part = rng.random(nE) < 0.05
        for name, f in (("steps", lambda: block(pool, mv, eps, S, prop, 4)), ("wide search", lambda: search(pool, mv, eps, S, False, part)), ("fine search", lambda: search(pool, mv, eps, S, True, part))):
            f() if name == "steps" else None; t0 = time.time(); x = f(); t1 = time.time(); e = eps if name == "steps" else x[1]; Lf = x[1] if name == "steps" else x[2]
            L = epass(pool, x[0], e, False, 64)["L"]; same = bool(abs(Lf.sum() - L) <= 1e-10 * abs(L) and L + B.prior_entropy(e) >= S["L"] + H0); ok &= same
            print(f"Q2 {name}: {same}, {int(x[3].sum()) if name != 'steps' else int(x[2].sum())} moved, bound {S['L'] + H0:.1f} -> {L + B.prior_entropy(e):.1f}, {t1 - t0:.1f} s; {len(_C['groups'])} colours")
    print("Q1, Q1b and Q2", "PASS" if ok else "FAIL"); return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
