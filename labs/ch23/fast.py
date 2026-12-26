"""Compiled E-step for the Chapter 23 firing model: the same sums as batch.firing and batch._chunk, in numba.

batch.py stays the reference. This module must reproduce it, firing by firing, before anything uses it:
    python -W error -m labs.ch23.fast [--smoke]
compares both on real smoke firings (check F1 below) and times them.

Layout. A chunk's crossings are flattened: firing f owns elements el[st[f]:st[f+1]] in front-to-back order, each with
its sub-ray mask (K,), per-sub-ray range (K,), mean range r, mean dr/dd and cosine of incidence. A firing's gradient
is a vector of 3 m + 3 entries: (d, log beta, logit t) of each of its m elements, then (kappa, offset, incidence).

Check, written before the first comparison:
 F1 (consistency with the reference, not verification) on the smoke firings at the initial and at the true
    parameters, with and without gradients: every firing's log p(E | z) table and every accumulated statistic (L, g, B,
    gg, Bg, fg, cl, n, X, Xy, yy, sw, reach, skipped) agree with batch._chunk to 1e-9 relative or 1e-12 absolute
 F2 (independent: scipy) log_ndtr agrees with scipy.special.log_ndtr to 1e-12 relative on [-60, 40]
History: the first comparison passed F1 (worst 1e-4 of the tolerance, 31-37 times faster on one core) and failed F2
at 5.6e-8: for x in (3, 6] the logarithm of 1 - 1e-9 lost digits. The log1p branch now starts at 0. F2 unchanged.
The second comparison failed F2 at 5.3e-11 only where scipy returns -0.0 (x near 37.7); the value there is
-0.5 erfc(x / sqrt 2), about -5e-311, a subnormal that scipy flushes and this function keeps. F2 stays failed.
 F2b (added after F2 failed, labelled as such) where scipy returns 0 for x > 30, log_ndtr equals -0.5 erfc(x / sqrt 2)
    to 1e-12 relative (log(1 - y) = -y to within y^2 / 2 there), and F2 holds everywhere else
"""
import math, sys, time
import numpy as np
from numba import njit

from labs.ch23 import batch as B

K, NQ, MMAX = B.K, B.NQ, B.MMAX
SP, S0, SD, BF, TF = B.SP, B.S0, B.SD, B.BF, B.TF
RMIN, RMAX = B.RMIN, B.RMAX
LU = B.LU
LOG2PI = math.log(2 * math.pi)


@njit(cache=True)
def log_ndtr(x):
    if x > 0.0:                                                          # log(1 - tail) keeps its digits only via log1p
        return math.log1p(-0.5 * math.erfc(x / math.sqrt(2.0)))
    if x > -20.0:
        return math.log(0.5 * math.erfc(-x / math.sqrt(2.0)))
    # asymptotic series for the far left tail, as scipy uses below -20
    x2 = x * x; s = 1.0; t = 1.0
    for k in range(1, 12):
        t *= -(2 * k - 1) / x2; s += t
    return -0.5 * x2 - math.log(-x) - 0.5 * LOG2PI + math.log(s)


@njit(cache=True)
def _echoes(R, H, n, out, xb, fb):
    """Chapter 22's echo peaks for sorted ranges R[:n] with heights H[:n]; writes peaks to out, returns their count.
    xb, fb: scratch for the search grid."""
    cnt = 0; i0 = 0
    while i0 < n:
        i1 = i0
        while i1 + 1 < n and R[i1 + 1] - R[i1] <= 8 * SP:
            i1 += 1
        if i1 == i0:
            out[cnt] = R[i0]; cnt += 1
        else:
            a = R[i0] - 4 * SP; b = R[i1] + 4 * SP; nx = int((b - a) / (SP / 50)) + 3
            x = xb[:nx]; f = fb[:nx]; dx = (b - a) / (nx - 1)
            for q in range(nx):
                x[q] = a + q * dx
                f[q] = 0.0
            x[nx - 1] = b
            c2 = math.exp(-dx * dx / (SP * SP))                          # Gaussian on a uniform grid by recurrence:
            for g in range(i0, i1 + 1):                                  # walk outward from each pulse, no exp per point
                q0 = min(max(int(round((R[g] - a) / dx)), 0), nx - 1); u0 = x[q0] - R[g]
                e = H[g] * math.exp(-u0 * u0 / (2 * SP * SP)); f[q0] += e
                rf = math.exp(-(2 * u0 * dx + dx * dx) / (2 * SP * SP)); ef = e
                for q in range(q0 + 1, nx):
                    ef *= rf; rf *= c2; f[q] += ef
                rb = math.exp((2 * u0 * dx - dx * dx) / (2 * SP * SP)); eb = e
                for q in range(q0 - 1, -1, -1):
                    eb *= rb; rb *= c2; f[q] += eb
            for q in range(1, nx - 1):
                if f[q] > f[q - 1] and f[q] >= f[q + 1]:
                    p = x[q]
                    for _ in range(30):
                        d1 = 0.0; d2 = 0.0
                        for g in range(i0, i1 + 1):
                            e = H[g] * math.exp(-(p - R[g]) ** 2 / (2 * SP * SP))
                            d1 += -(p - R[g]) / SP ** 2 * e; d2 += ((p - R[g]) ** 2 / SP ** 4 - 1 / SP ** 2) * e
                        st = -d1 / d2 if d2 < 0 else 0.0
                        p += st
                        if abs(st) < 1e-13:
                            break
                    out[cnt] = p; cnt += 1
        i0 = i1 + 1
    for i in range(1, cnt):                                              # insertion sort (at most 6 values)
        v = out[i]; k = i - 1
        while k >= 0 and out[k] > v:
            out[k + 1] = out[k]; k -= 1
        out[k + 1] = v
    return cnt


@njit(cache=True)
def _gauss(rho, p, cs, dp, kap, off, cinc, sig, g, NPL):
    mu = p * (1 + kap) + off + cinc * (1 / cs - 1); r_ = rho - mu; s2 = sig * sig
    f = r_ / s2
    for k in range(NPL):
        g[k] += f * (1 + kap) * dp[k]
    g[NPL] += f * p; g[NPL + 1] += f; g[NPL + 2] += f * (1 / cs - 1)
    return -0.5 * math.log(2 * math.pi * s2) - 0.5 * r_ * r_ / s2


@njit(cache=True)
def firing_nb(m, js, msk, s, r, drdd, cs, c, r1, r2, lb, lt, gl, want, logp, Gz, Ez, Xz):
    """One firing. m elements (front to back); msk (m,K) bool, s (m,K), r, drdd, cs (m,); event (c, r1, r2);
    lb, lt per map element; gl = (kap, off, cinc, sig, pf, pc). Writes for every existence pattern z (bit e of z is
    element e): logp[z], Gz[z] (posterior mean gradient, 3m+3), Ez[z] = (E foreground, E clutter),
    Xz[z] = WLS sums (X 3x3, Xy 3, yy, sw) flattened to 14."""
    kap, off, cinc, sig, pf, pc = gl[0], gl[1], gl[2], gl[3], gl[4], gl[5]
    NPL = 3 * m; NP = NPL + 3
    near = r[0] if m > 0 else RMAX
    nfg = NQ + 1
    lpf = np.empty(nfg); lpf[0] = math.log1p(-pf)
    for q in range(1, nfg):
        lpf[q] = math.log(pf / NQ)
    nz = 1 << m
    # work arrays: returns (at most m + 1), terms (bounded below)
    MAXR = m + 1
    rr = np.empty(MAXR); lnS = np.empty(MAXR); rcs = np.empty(MAXR)
    dl = np.zeros((MAXR, NP)); dr = np.zeros((MAXR, NP))
    zeta = np.empty(MAXR); l1 = np.empty(MAXR); l0 = np.empty(MAXR)
    MAXT = nfg * (1 << MAXR) * 4
    tw = np.empty(MAXT); tg = np.zeros((MAXT, NP)); tfg = np.zeros(MAXT, np.bool_); tcl = np.zeros(MAXT, np.bool_)
    trow = np.zeros((MAXT, 2, 3)); tnr = np.zeros(MAXT, np.int64)
    pk = np.empty(MAXR); Rs = np.empty(MAXR); Hs = np.empty(MAXR); ordr = np.empty(MAXR, np.int64)
    Pp = np.empty(MAXR); Pcs = np.empty(MAXR); Pd = np.zeros((MAXR, NP))
    gD = np.zeros(NP); gt = np.zeros(NP); dg = np.zeros(NP)
    ex = np.empty(m, np.int64)
    T = np.empty(K); wT = np.empty(K)
    NXMAX = int((MAXR * 8 * SP + 8 * SP) / (SP / 50)) + 8; xb = np.empty(NXMAX); fb = np.empty(NXMAX)
    cn = np.empty(1 << m, np.int64); cmin = np.empty(1 << m); cP = np.empty((1 << m, MAXR)); cC = np.empty((1 << m, MAXR))
    cD = np.empty((1 << m, MAXR, NP))
    for z in range(nz):
        if logp[z] != logp[z]:                                           # NaN on entry: the caller does not need this pattern
            continue
        cn[:] = -1
        ne = 0
        for e in range(m):
            if (z >> e) & 1:
                ex[ne] = e; ne += 1
        nt = 0
        for fq in range(nfg):
            # ---- returns in front-to-back order (ret_signals)
            R = 0; fgT = 1.0
            if fq > 0:
                qf = (fq - 1 + 0.5) / NQ; rf = RMIN + qf * (near - RMIN)
                dl[R, :] = 0.0; dr[R, :] = 0.0
                if m > 0:
                    dr[R, 0] = qf * drdd[0]; dl[R, 0] = -2.0 / rf * dr[R, 0]
                rr[R] = rf; lnS[R] = math.log(BF) - 2 * math.log(rf); rcs[R] = 1.0; R += 1; fgT = TF * TF
            for a_ in range(ne):
                e = ex[a_]
                dl[R, :] = 0.0; dr[R, :] = 0.0
                for k in range(K):
                    T[k] = fgT
                for b_ in range(ne):
                    e2 = ex[b_]
                    if e2 == e:
                        continue
                    t2 = 1.0 / (1.0 + math.exp(-lt[js[e2]])); anyf = False
                    for k in range(K):
                        if msk[e, k] and msk[e2, k] and s[e2, k] < s[e, k]:
                            T[k] = T[k] * t2 * t2; anyf = True
                    if anyf:
                        dl[R, 3 * e2 + 2] = 2 * (1 - t2)               # factor; times share of front weight below
                tot = 0.0
                for k in range(K):
                    wT[k] = (1.0 / K) * (1.0 if msk[e, k] else 0.0) * T[k]; tot += wT[k]
                for b_ in range(ne):
                    e2 = ex[b_]
                    if e2 == e or dl[R, 3 * e2 + 2] == 0.0:
                        continue
                    sf = 0.0
                    for k in range(K):
                        if msk[e, k] and msk[e2, k] and s[e2, k] < s[e, k]:
                            sf += wT[k]
                    dl[R, 3 * e2 + 2] = dl[R, 3 * e2 + 2] * sf / tot
                lnS[R] = lb[js[e]] + math.log(cs[e]) - 2 * math.log(r[e]) + math.log(tot)
                dl[R, 3 * e + 1] = 1.0; dl[R, 3 * e] = -2.0 / r[e] * drdd[e]
                dr[R, 3 * e] = drdd[e]; rr[R] = r[e]; rcs[R] = cs[e]; R += 1
            for i in range(R):
                zeta[i] = (lnS[i] - math.log(S0)) / SD; l1[i] = log_ndtr(zeta[i]); l0[i] = log_ndtr(-zeta[i])
            # ---- detection subsets
            for D in range(1 << R):
                if c == 0 and D != 0:                                    # no echo: only "nothing detected" has terms
                    continue
                lD = 0.0; nd = 0
                for i in range(R):
                    if (D >> i) & 1:
                        lD += l1[i]; nd += 1
                    else:
                        lD += l0[i]
                # peaks of the detected pulses (peaks_with_grad)
                npk = 0
                Dp = (D >> 1) if fq > 0 else D                           # the detected elements as a subset
                hasfg = fq > 0 and (D & 1) == 1
                usec = fq > 0 and Dp != 0 and cn[Dp] >= 0 and ((not hasfg) or cmin[Dp] - rr[0] > 8 * SP)
                if nd > 0 and usec:                                      # peaks of the elements, cached at fq = 0:
                    o_ = 0                                               # a common height factor moves no peak
                    if hasfg:
                        Pp[0] = rr[0]; Pcs[0] = rcs[0]; Pd[0, :] = dr[0, :]; o_ = 1
                    for a_ in range(cn[Dp]):
                        Pp[a_ + o_] = cP[Dp, a_]; Pcs[a_ + o_] = cC[Dp, a_]; Pd[a_ + o_, :] = cD[Dp, a_, :]
                    npk = cn[Dp] + o_
                elif nd > 0:
                    q_ = 0
                    for i in range(R):                                   # detected returns, insertion-sorted by range
                        if (D >> i) & 1:
                            k = q_ - 1
                            while k >= 0 and Rs[k] > rr[i]:
                                Rs[k + 1] = Rs[k]; ordr[k + 1] = ordr[k]; k -= 1
                            Rs[k + 1] = rr[i]; ordr[k + 1] = i; q_ += 1
                    for q_ in range(nd):
                        Hs[q_] = math.exp(lnS[ordr[q_]])
                    iso = True
                    for q_ in range(nd - 1):
                        if not (Rs[q_ + 1] - Rs[q_] > 8 * SP):
                            iso = False
                    if c == 1 and nd >= 2 and iso:                       # one echo cannot come from separate peaks
                        continue
                    if nd == 1 or iso:
                        for q_ in range(nd):
                            Pp[q_] = Rs[q_]; Pcs[q_] = rcs[ordr[q_]]; Pd[q_, :] = dr[ordr[q_], :]
                        npk = nd
                    else:
                        npk = _echoes(Rs, Hs, nd, pk, xb, fb)
                        for a_ in range(npk):
                            p = pk[a_]; Pd[a_, :] = 0.0
                            ng = 0; gi0 = -1; best = 1e300; bi = -1
                            for q_ in range(nd):
                                if abs(Rs[q_] - p) < 8 * SP:
                                    ng += 1; gi0 = q_
                                    if abs(Rs[q_] - p) < best:
                                        best = abs(Rs[q_] - p); bi = q_
                            if ng == 1 and abs(Rs[gi0] - p) < 1e-12:
                                Pp[a_] = p; Pcs[a_] = rcs[ordr[gi0]]; Pd[a_, :] = dr[ordr[gi0], :]; continue
                            Fp = 0.0
                            for q_ in range(nd):
                                if abs(Rs[q_] - p) < 8 * SP:
                                    ei = math.exp(-(p - Rs[q_]) ** 2 / (2 * SP * SP)); Fp += Hs[q_] * ei * ((Rs[q_] - p) ** 2 / SP ** 2 - 1)
                            for q_ in range(nd):
                                if abs(Rs[q_] - p) < 8 * SP:
                                    ei = math.exp(-(p - Rs[q_]) ** 2 / (2 * SP * SP))
                                    fr = Hs[q_] * ei * (1 - (Rs[q_] - p) ** 2 / SP ** 2); fh = ei * (Rs[q_] - p) * Hs[q_]
                                    for k in range(NP):
                                        Pd[a_, k] += -fr * dr[ordr[q_], k] / Fp - fh * dl[ordr[q_], k] / Fp
                            Pp[a_] = p; Pcs[a_] = rcs[ordr[bi]]
                    if fq == 0:
                        cn[D] = npk; cmin[D] = Rs[0]
                        for a_ in range(npk):
                            cP[D, a_] = Pp[a_]; cC[D, a_] = Pcs[a_]; cD[D, a_, :] = Pd[a_, :]
                # does any event case apply? (the reference yields no term otherwise)
                if npk == 0:
                    anyuse = c == 0 or c == 1
                elif npk == 1:
                    anyuse = c == 1 or (c == 2 and (r2 > Pp[0] or r1 < Pp[0]))
                else:
                    anyuse = c == 2
                if not anyuse:
                    continue
                # detection gradient, once per subset
                if want:
                    gD[:] = 0.0
                    for i in range(R):
                        if (D >> i) & 1:
                            f = math.exp(-0.5 * zeta[i] ** 2 - 0.5 * LOG2PI - l1[i]) / SD
                        else:
                            f = -math.exp(-0.5 * zeta[i] ** 2 - 0.5 * LOG2PI - l0[i]) / SD
                        for k in range(NP):
                            gD[k] += f * dl[i, k]
                base = lpf[fq] + lD; isfg = fq > 0
                # ---- event terms (event_terms): each case appends one term
                L = RMAX - RMIN
                for case in range(4):
                    # case meanings depend on (c, npk); items are (rho, peak index) pairs
                    use = False; cl = False; extra = 0.0; n_it = 0; it_r = (0.0, 0.0); it_p = (0, 0); gap_case = False
                    if npk == 0:
                        if case == 0 and c == 0:
                            use = True
                        elif case == 0 and c == 1:
                            use = True; cl = True; extra = LU
                    elif npk == 1:
                        if c == 1 and case == 0:
                            use = True; n_it = 1; it_r = (r1, 0.0); it_p = (0, 0)
                        elif c == 2 and case == 0 and r2 > Pp[0]:
                            use = True; cl = True; extra = LU; n_it = 1; it_r = (r1, 0.0); it_p = (0, 0)
                        elif c == 2 and case == 1 and r1 < Pp[0]:
                            use = True; cl = True; extra = LU; n_it = 1; it_r = (r2, 0.0); it_p = (0, 0)
                    else:
                        if c == 2:
                            if case == 0:
                                use = True; n_it = 2; it_r = (r1, r2); it_p = (0, npk - 1)
                            elif case == 1:
                                use = True; cl = True; n_it = 2; it_r = (r1, r2); it_p = (0, npk - 1); gap_case = True
                                gap = Pp[npk - 1] - Pp[0]; extra = math.log(gap / L)
                            elif case == 2 and r1 < Pp[0]:
                                use = True; cl = True; extra = LU; n_it = 1; it_r = (r2, 0.0); it_p = (npk - 1, 0)
                            elif case == 3 and r2 > Pp[npk - 1]:
                                use = True; cl = True; extra = LU; n_it = 1; it_r = (r1, 0.0); it_p = (0, 0)
                    if not use:
                        continue
                    gt[:] = 0.0
                    if gap_case:
                        gap = Pp[npk - 1] - Pp[0]
                        for k in range(NP):
                            gt[k] = (Pd[npk - 1, k] - Pd[0, k]) / gap
                    v = (math.log(pc) if cl else math.log1p(-pc)) + extra
                    for q_ in range(n_it):
                        pi_ = it_p[q_]; rho = it_r[q_]
                        v += _gauss(rho, Pp[pi_], Pcs[pi_], Pd[pi_], kap, off, cinc, sig, gt, NPL)
                        trow[nt, q_, 0] = Pp[pi_]; trow[nt, q_, 1] = 1.0 / Pcs[pi_] - 1; trow[nt, q_, 2] = rho - Pp[pi_]
                    tnr[nt] = n_it
                    if want:
                        for k in range(NP):
                            tg[nt, k] = gt[k] + gD[k]
                    tw[nt] = base + v; tfg[nt] = isfg; tcl[nt] = cl; nt += 1
        # ---- combine the terms of this z
        if nt == 0:
            logp[z] = -np.inf; continue
        mx = tw[0]
        for t in range(1, nt):
            if tw[t] > mx:
                mx = tw[t]
        sm = 0.0
        for t in range(nt):
            sm += math.exp(tw[t] - mx)
        lz = mx + math.log(sm); logp[z] = lz
        if want:
            Gz[z, :NP] = 0.0; Ez[z, 0] = 0.0; Ez[z, 1] = 0.0; Xz[z, :] = 0.0
            for t in range(nt):
                w = math.exp(tw[t] - lz)
                if tfg[t]:
                    Ez[z, 0] += w
                if tcl[t]:
                    Ez[z, 1] += w
                if w < 1e-300:
                    continue
                for k in range(NP):
                    Gz[z, k] += w * tg[t, k]
                for q_ in range(tnr[t]):
                    x0, x2, y = trow[t, q_, 0], trow[t, q_, 1], trow[t, q_, 2]
                    xv = (x0, 1.0, x2)
                    for a_ in range(3):
                        for b_ in range(3):
                            Xz[z, 3 * a_ + b_] += w * xv[a_] * xv[b_]
                        Xz[z, 9 + a_] += w * xv[a_] * y
                    Xz[z, 12] += w * y * y; Xz[z, 13] += w


@njit(cache=True)
def chunk_nb(st, js, msk, s, r, drdd, cs, oc, o1, o2, lb, lt, eps, gl, want, nE,
             logp_out, lp_st, g, Bm, gg, Bg, sc, X, Xy, reach, Lfo):
    """All firings of a chunk; accumulates exactly what batch._chunk does. sc = (L, fg, cl, n, yy, sw, skipped)."""
    nf = len(st) - 1
    Gz = np.zeros((1 << MMAX, 3 * MMAX + 3)); Ez = np.zeros((1 << MMAX, 2)); Xz = np.zeros((1 << MMAX, 14))
    for f in range(nf):
        a, b = st[f], st[f + 1]; m = b - a
        if m > MMAX:
            sc[6] += 1; continue
        for e in range(m):
            reach[js[a + e]] += 1
        nz = 1 << m; lp = logp_out[lp_st[f]:lp_st[f] + nz]
        firing_nb(m, js[a:b], msk[a:b], s[a:b], r[a:b], drdd[a:b], cs[a:b], oc[f], o1[f], o2[f], lb, lt, gl, want, lp, Gz, Ez, Xz)
        NP = 3 * m + 3
        gf = np.zeros(NP); Lf = 0.0
        for z in range(nz):
            q = 1.0
            for e in range(m):
                q *= eps[js[a + e]] if (z >> e) & 1 else 1 - eps[js[a + e]]
            if lp[z] != lp[z]:                                           # left out on request (see firing_nb)
                continue
            if q > 0:
                Lf += q * lp[z]
            if not want or q == 0 or lp[z] == -np.inf:
                continue
            for k in range(NP):
                gf[k] += q * Gz[z, k]
            sc[1] += q * Ez[z, 0]; sc[2] += q * Ez[z, 1]
            for a_ in range(3):
                for b_ in range(3):
                    X[a_, b_] += q * Xz[z, 3 * a_ + b_]
                Xy[a_] += q * Xz[z, 9 + a_]
            sc[4] += q * Xz[z, 12]; sc[5] += q * Xz[z, 13]
        sc[0] += Lf; sc[3] += 1; Lfo[f] = Lf
        if not want:
            continue
        for e in range(m):
            j = js[a + e]
            for u in range(3):
                g[j, u] += gf[3 * e + u]
                for v in range(3):
                    Bm[j, u, v] += gf[3 * e + u] * gf[3 * e + v]
        for u in range(3):
            gg[u] += gf[3 * m + u]
            for v in range(3):
                Bg[u, v] += gf[3 * m + u] * gf[3 * m + v]


def flatten(cr):
    """batch.crossings output -> flat arrays (all elements kept; chunk_nb skips firings with more than MMAX)."""
    n = np.array([len(c) for c in cr], np.int64); st = np.concatenate([[0], np.cumsum(n)]); N = int(st[-1])
    js = np.empty(N, np.int64); msk = np.zeros((N, K), bool); s = np.zeros((N, K)); r = np.empty(N); dd = np.empty(N); cs = np.empty(N)
    i = 0
    for c in cr:
        for (j, m_, s_, r_, d_, c_) in c:
            js[i] = j; msk[i] = m_; s[i] = s_; r[i] = r_; dd[i] = d_; cs[i] = c_; i += 1
    return st, js, msk, s, r, dd, cs


def chunk(a, b, th, eps, want, G=None, crossings=None, sel=None, fsel=None):
    """Drop-in for batch._chunk(args) on firings a:b. G and crossings default to batch's; batch run as a script
    passes its own (python -m makes it __main__, a second module object)."""
    G = B.G if G is None else G; crossings = B.crossings if crossings is None else crossings
    cr = crossings(G["o"][a:b], G["u"][a:b], th["d"]); nE = len(th["d"])
    st, js, msk, s, r, dd, cs = flatten(cr)
    if sel is not None:                                                  # only firings that touch a selected element
        n0 = np.diff(st); fl = np.zeros(len(n0), bool)                    # now (sel) or before the move (fsel)
        np.logical_or.at(fl, np.repeat(np.arange(len(n0)), n0), sel[js]); fl |= fsel[a:b]
        out = chunk_subset(st, js, msk, s, r, dd, cs, G["obs"][a:b], fl, th, eps, nE)
        return out
    obs = G["obs"][a:b]; oc = np.array([x[0] for x in obs], np.int64); o1 = np.array([x[1] for x in obs]); o2 = np.array([x[2] for x in obs])
    n = np.diff(st); nz = np.where(n <= MMAX, 1 << np.minimum(n, 62), 0); lp_st = np.concatenate([[0], np.cumsum(nz)])
    logp = np.zeros(int(lp_st[-1])); g = np.zeros((nE, 3)); Bm = np.zeros((nE, 3, 3)); gg = np.zeros(3); Bg = np.zeros((3, 3))
    sc = np.zeros(7); X = np.zeros((3, 3)); Xy = np.zeros(3); reach = np.zeros(nE, np.int64); Lfo = np.zeros(len(n))
    gl = np.array([th["kap"], th["off"], th["cinc"], th["sig"], th["pf"], th["pc"]], float)
    chunk_nb(st, js, msk, s, r, dd, cs, oc, o1, o2, th["lb"], th["lt"], eps, gl, bool(want), nE, logp, lp_st, g, Bm, gg, Bg, sc, X, Xy, reach, Lfo)
    tables = [(js[st[f]:st[f + 1]], logp[lp_st[f]:lp_st[f + 1]][PERM[n[f]]]) for f in range(len(n)) if n[f] <= MMAX]
    return dict(L=sc[0], skipped=int(sc[6]), tables=tables, g=g, B=Bm, gg=gg, Bg=Bg, fg=sc[1], cl=sc[2], n=int(sc[3]),
                X=X, Xy=Xy, yy=sc[4], sw=sc[5], reach=reach, Lf=Lfo, cnt=n, jsf=js)


def chunk_subset(st, js, msk, s, r, dd, cs, obs, fl, th, eps, nE):
    """Per-firing bound terms for the flagged firings only (no gradients); incidence for all firings."""
    n = np.diff(st); idx = np.nonzero(fl)[0]
    take = fl[np.repeat(np.arange(len(n)), n)]                           # crossings of the flagged firings
    st2 = np.concatenate([[0], np.cumsum(n[idx])])
    oc = np.array([obs[i][0] for i in idx], np.int64); o1 = np.array([obs[i][1] for i in idx]); o2 = np.array([obs[i][2] for i in idx])
    n2 = n[idx]; nz = np.where(n2 <= MMAX, 1 << np.minimum(n2, 62), 0); lp_st = np.concatenate([[0], np.cumsum(nz)])
    logp = np.zeros(int(lp_st[-1])); g = np.zeros((nE, 3)); Bm = np.zeros((nE, 3, 3)); gg = np.zeros(3); Bg = np.zeros((3, 3))
    sc = np.zeros(7); X = np.zeros((3, 3)); Xy = np.zeros(3); reach = np.zeros(nE, np.int64); Lfo = np.zeros(len(idx))
    gl = np.array([th["kap"], th["off"], th["cinc"], th["sig"], th["pf"], th["pc"]], float)
    chunk_nb(st2, js[take], msk[take], s[take], r[take], dd[take], cs[take], oc, o1, o2, th["lb"], th["lt"], eps, gl, False, nE,
             logp, lp_st, g, Bm, gg, Bg, sc, X, Xy, reach, Lfo)
    Lf = np.full(len(n), np.nan); Lf[idx] = Lfo                           # NaN: not computed (unchanged)
    return dict(Lf=Lf, cnt=n, jsf=js)


def _bits_to_product_order(m):
    """Index map from batch's product((0,1), repeat=m) order (first element = most significant) to bit order here."""
    return np.array([sum(((zi >> (m - 1 - e)) & 1) << e for e in range(m)) for zi in range(1 << m)], np.int64)


PERM = [_bits_to_product_order(m) for m in range(MMAX + 1)]


def bound_from_tables(tables, eps):
    """Vectorised batch.bound_from_tables: tables grouped by element count."""
    L = 0.0
    for m, (J, LP) in _groups(tables).items():
        Q = _q(J, LP, eps, m); L += float(np.where(Q > 0, Q * LP, 0.0).sum())
    return L + B.prior_entropy(eps)


def _groups(tables):
    gid = id(tables)
    if _GC.get("id") != gid:                                             # tables do not change within one E-pass
        g = {}
        for js, lp in tables:
            g.setdefault(len(js), ([], []))[0].append(js); g[len(js)][1].append(lp)
        _GC.clear(); _GC.update(id=gid, g={m: (np.array(a, np.int64).reshape(len(a), m), np.array(b)) for m, (a, b) in g.items()}, ref=tables)
    return _GC["g"]


_GC = {}
ZS = [np.array(list(__import__("itertools").product((0, 1), repeat=m)), bool).reshape(1 << m, m) for m in range(MMAX + 1)]


def _q(J, LP, eps, m):
    if m == 0:
        return np.ones_like(LP)
    E = eps[J][:, None, :]; return np.prod(np.where(ZS[m][None], E, 1 - E), axis=2)


def eps_step(tables, eps, active):
    """Vectorised batch.eps_step (same targets, same halving in logit space)."""
    A = np.zeros(len(eps))
    for m, (J, LP) in _groups(tables).items():
        if m == 0:
            continue
        E = eps[J][:, None, :]; q = np.where(ZS[m][None], E, 1 - E)
        for k in range(m):
            qo = np.prod(np.delete(q, k, axis=2), axis=2)
            pos = (qo * LP)[:, ZS[m][:, k]].sum(1); neg = (qo * LP)[:, ~ZS[m][:, k]].sum(1)
            np.add.at(A, J[:, k], pos - neg)
    L0 = bound_from_tables(tables, eps); lo = B._logit(eps); tgt = np.where(active, np.clip(A, -700, 700), lo)
    for h in range(13):
        new = B.expit(lo + (tgt - lo) / 2 ** h); L1 = bound_from_tables(tables, new)
        if L1 >= L0:
            return new, L1, h
    return eps, L0, 13


def compare(ref, new):
    worst = 0.0; where = ""
    for k in ("L", "skipped", "g", "B", "gg", "Bg", "fg", "cl", "n", "X", "Xy", "yy", "sw", "reach"):
        a, b = np.asarray(ref[k], float), np.asarray(new[k], float)
        d = np.abs(a - b); tol = np.maximum(1e-9 * np.abs(a), 1e-12); rel = float((d / tol).max()) if d.size else 0.0
        if rel > worst:
            worst, where = rel, k
    for (ja, la), (jb, lb_) in zip(ref["tables"], new["tables"]):
        assert np.array_equal(ja, jb)
        lb2 = lb_                                                        # chunk() already returns product order
        fin = np.isfinite(la)
        assert np.array_equal(fin, np.isfinite(lb2))
        d = np.abs(la[fin] - lb2[fin]); tol = np.maximum(1e-9 * np.abs(la[fin]), 1e-12); rel = float((d / tol).max()) if d.size else 0.0
        if rel > worst:
            worst, where = rel, "tables"
    assert len(ref["tables"]) == len(new["tables"])
    return worst, where


def main(smoke):
    from scipy.special import log_ndtr as ref_ndtr
    x = np.linspace(-60, 40, 20001); a = ref_ndtr(x); b = np.array([log_ndtr(v) for v in x])
    f2 = float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-300)))
    print("F2 log_ndtr max relative difference", f2, "PASS" if f2 < 1e-12 else "FAIL")
    zero = a == 0; y = np.array([-0.5 * math.erfc(v / math.sqrt(2.0)) for v in x[zero]])
    tail = float(np.max(np.abs(b[zero] - y) / np.maximum(np.abs(y), 1e-320))) if zero.any() else 0.0
    rest = float(np.max(np.abs(a - b)[~zero] / np.abs(a[~zero])))
    f2b = bool(np.all(x[zero] > 30) and tail < 1e-12 and rest < 1e-12)
    print("F2b where scipy is 0:", int(zero.sum()), "points, min x", float(x[zero].min()) if zero.any() else None,
          "relative to -erfc/2", tail, "; elsewhere", rest, "PASS" if f2b else "FAIL")
    rng = np.random.default_rng(2300)
    P, off, tr, pl = B.scene(rng); o, u = B.firings(True); B._init(P, off, pl, o, u, None)
    th_true = dict(d=tr["d"], lb=tr["lb"], lt=tr["lt"], **B.TRUTH)
    obs = B.simulate(o, u, th_true, tr["z"], rng); B._init(P, off, pl, o, u, obs)
    nE = len(tr["d"]); n = 2000 if smoke else len(obs); sel = slice(0, n)
    th0 = dict(d=np.zeros(nE), lb=np.full(nE, np.log(0.2)), lt=np.zeros(nE), **B.INIT)
    worst_all = 0.0
    for name, th, eps in (("initial", th0, np.full(nE, 0.9)), ("truth", th_true, np.where(tr["z"], 0.99, 0.01))):
        for want in (False, True):
            t0 = time.time()
            if smoke:
                ref = B._chunk((0, n, th, eps, want))
            else:                                                        # the reference's own parallel E-pass
                import os
                from concurrent.futures import ProcessPoolExecutor
                W = int(os.environ.get("WORKERS", "8"))
                with ProcessPoolExecutor(W, initializer=B._init, initargs=(P, off, pl, o, u, obs)) as pool:
                    ref = B.epass(pool, th, eps, want, 8 * W)
            t1 = time.time()
            chunk(0, min(n, 50), th, eps, want)                         # compile
            t2 = time.time(); new = chunk(0, n, th, eps, want); t3 = time.time()
            w, k = compare(ref, new); worst_all = max(worst_all, w)
            print(f"F1 {name} want={want} firings {n}: worst |diff|/tol {w:.3g} ({k}); reference {t1 - t0:.1f} s, compiled {t3 - t2:.2f} s, x{(t1 - t0) / max(t3 - t2, 1e-9):.0f}")
    print("F1", "PASS" if worst_all <= 1.0 else "FAIL", worst_all)
    return worst_all <= 1.0 and f2b


if __name__ == "__main__":
    sys.exit(0 if main("--smoke" in sys.argv) else 1)
