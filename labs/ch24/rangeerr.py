"""Chapter 24 lab: which range-error terms the walk can identify, and their values under the reference poses.

    python -W error -m labs.ch24.rangeerr RUNS_DIR [--smoke]

Data: Chapter 20's region (the 2 x 2 block of 25 m squares with the most returns), real returns with duplicates
removed, each with its sensor origin and sweep (runs/ch20/obs/{full,smoke}/chunks). No survey is read before the last
step, which only compares.
Surfaces are found in the returns themselves: 0.5 m voxels whose points are planar (at least 50 points, thickness
sqrt(l3) below 1.5 cm, both in-plane spreads sqrt(l2) above 10 cm) become patches with a normal n and a centre c.
For return i on patch s, seen from origin o_i along unit direction u_i at range rho_i, the residual along the normal is
    y_i = n . (p_i - c_s) = h_s + (n . u_i) (kappa rho_i + b + c_inc (1 / |n . u_i| - 1)) + noise,
Section 22.8's scale, offset and incidence terms, with one free offset h_s per patch (which also absorbs the patch's
own fit). Returns at incidence beyond 80 deg (|n . u| < 0.17) are left out and counted.
Estimates: least squares after removing each patch's mean (Frisch-Waugh-Lovell), standard errors by a bootstrap over
patches (200 resamples), Fisher information of the three terms with sigma taken from the residuals, its condition number
after scaling each column to unit length, and the variance inflation of each term when the per-sweep poses are free
(6 parameters per sweep: translation and rotation about the sensor origin), computed on a sample of 2 million returns.

Checks, written before running:
 C1 (known answer, synthetic) the real geometry with y replaced by h_s + (n . u)(kappa rho + b + c (...)) + N(0, 1.5 cm),
    kappa = -0.002, b = 2 cm, c = 1 cm: the estimates lie within 3 bootstrap standard errors of the truth
 C2 (accounting) returns on patches + returns beyond 80 deg + returns in non-planar or sparse voxels = region returns
Predictions, not checks: with fixed poses all three terms are identifiable (condition number below 100); with free
poses the offset b and the scale kappa are inflated more than tenfold.
Answerability, before the first run: the 1 cm differences Chapter 6 found between range bands against the survey are
answerable if the bootstrap standard error of b is below 3 mm; the run reports the standard errors first.
Comparison (not a check, because the reference poses were registered to the survey): the bias the fit predicts per
range band against Chapter 6's medians, -2.0 cm at 2-4 m (the return lands behind the surface) and +3.2 cm beyond
25 m (in front of it).
History: the first smoke run stopped on a singular matrix in the bootstrap. The cause is the design, not the data:
along the normal, the incidence term is c (n . u)(1 / |n . u| - 1) = c (sign(n . u) - n . u). A patch is seen from one
side only, so sign(n . u) is constant on it and the patch offset h_s absorbs it; what is left, -c (n . u), is the
offset column with the opposite sign. Only kappa and b - c can be estimated from patch residuals. The prediction that
all three are identifiable FAILED, and C1 as written cannot be computed (recorded as failed). Added after that run, and
marked as such: C1b, the synthetic known answer for kappa and b - c; the fit now reports the rank and the singular
values of the three-term design and estimates kappa and b - c.
The same smoke run gave kappa = 0.016 (se 0.0037) and b - c = 6.1 cm. Cause tests: diag_pose.py (pose error
between visits: not supported, the smoke region has 1,654 visits for 1,641 patches), diag_plane.py (missing tilt
nuisance: not supported, tilts hold 2 % of the design variance; but its pipeline known answer returned kappa +0.0070
for a truth of -0.002), diag_eiv.py (errors in variables: the measured range in the regressor carries the noise that
is in y; predicted bias 0.00878, observed 0.00880; with the range to the fitted plane as regressor kappa came back to
-0.00202; its E1 and E2 missed b - c by 0.2 and 0.5 mm, so not supported as written), diag_refit.py (that miss comes from
refitting the planes from the moved returns: without refit the fit is exact to 1e-17; supported).
Changed after those tests: the regressor is rho_plane = n . (c - o) / (n . u), the range to the fitted plane, not the
measured range. Added, written before the next run: C1c, the known answer through the whole pipeline (returns moved
onto their planes, range error and N(0, 1.5 cm) noise added along each beam, planes refitted): kappa within 3 se of
the truth and b - c within 1 mm (the refit bias found by diag_refit.py is 0.2-0.5 mm; 1 mm is a third of the 3 mm
the answerability criterion needs).
The full region's cause test diag_refit.py F1 missed its 1e-9 criterion by 5e-7; diag_sides.py traced it to one
patch seen from both sides (4,283 of 19.1 million returns), where sign(n . u) varies and the patch offset cannot
absorb c sign(n . u). Changed after that test: one offset per patch and side. With it F1 is exact to 3e-17.
SMOKE (--smoke): Chapter 20's smoke region, 50 resamples, 200,000 returns for the free-pose inflation.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import scipy.linalg as sla
from scipy.sparse import csr_matrix, diags
from recon3d.runrec import RunRecord
import labs.ch16.surfaces as M
import labs.ch20.obs as O20

VOX, MINPTS, THICK, SPREAD, MAXINC = 0.5, 50, 0.015, 0.10, 0.17
CH6 = {"2-4 m": 0.020, "beyond 25 m": -0.032}                            # Chapter 6, as range error rho_meas - rho_true


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def region_returns(runs, tag):
    """The region's returns with duplicates removed: P (float64 of the stored float32), sensor origin (float32-rounded,
    as Chapter 20's loader), sweep. Cut out one chunk at a time and cached in runs/ch24/rangeerr/TAG/region.npz, so the
    fits can run on a machine without the 21 GB of chunks. Same values and order as Chapter 20's load()."""
    cache = Path(runs) / "ch24/rangeerr" / tag / "region.npz"
    if not cache.exists():
        out20 = Path(runs) / "ch20/obs" / tag; M.init(out20); sqs = O20.region(O20.counts(out20 / "chunks"))
        lo = np.array(sqs).min(0) * M.TILE; hi = (np.array(sqs).max(0) + 1) * M.TILE; Ps, Os, Ss = [], [], []
        for f in sorted((out20 / "chunks").glob("*.npz")):
            z = np.load(f); P = z["P"].astype(np.float32); m = np.all((P[:, :2] >= lo) & (P[:, :2] < hi), 1) & ((z["F"] & 1) == 0)
            g = z["G"][m]; Ps.append(P[m]); Os.append(z["O"][g].astype(np.float32)); Ss.append(z["S"][g].astype(np.int32))
        cache.parent.mkdir(parents=True, exist_ok=True); tmp = cache.with_suffix(".tmp.npz")
        np.savez(tmp, P=np.concatenate(Ps), O=np.concatenate(Os), S=np.concatenate(Ss), lo=lo, hi=hi); tmp.rename(cache)
    z = np.load(cache)
    return z["P"].astype(np.float64), z["O"].astype(np.float64), z["S"]


def patches(P):
    """Planar 0.5 m voxels: per return its patch index (-1 if none), and per patch normal and centre."""
    k = np.floor(P / VOX).astype(np.int64); key = (k[:, 0] * 1_000_003 + k[:, 1]) * 1_000_003 + k[:, 2]
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); inv = inv.ravel()
    S1 = np.zeros((len(u), 3)); np.add.at(S1, inv, P); c = S1 / cnt[:, None]; Q = P - c[inv]
    C = np.zeros((len(u), 3, 3))
    for a in range(3):
        for b in range(a, 3):
            C[:, a, b] = C[:, b, a] = np.bincount(inv, Q[:, a] * Q[:, b], len(u)) / cnt
    w, v = np.linalg.eigh(C); n = v[:, :, 0]
    ok = (cnt >= MINPTS) & (np.sqrt(np.maximum(w[:, 0], 0)) < THICK) & (np.sqrt(np.maximum(w[:, 1], 0)) > SPREAD)
    pid = np.full(len(u), -1); pid[ok] = np.arange(ok.sum())
    return pid[inv], n[ok], c[ok], dict(voxels=int(len(u)), sparse=int((cnt < MINPTS).sum()), planar=int(ok.sum()))


def design(P, O, pid, n, c):
    d = P - O; rho = np.linalg.norm(d, axis=1); u = d / rho[:, None]; nn = n[pid]; nu = (nn * u).sum(1)
    y = (nn * (P - c[pid])).sum(1); rp = (nn * (c[pid] - O)).sum(1) / nu      # range to the fitted plane, not the noisy measured range
    X = np.stack([nu * rp, nu, nu * (1 / np.abs(nu) - 1)], 1)
    return y, X, rho, nu


def center(v, pid, npatch):
    cnt = np.bincount(pid, minlength=npatch)
    if v.ndim == 1:
        return v - (np.bincount(pid, v, npatch) / np.maximum(cnt, 1))[pid]
    return np.stack([center(v[:, j], pid, npatch) for j in range(v.shape[1])], 1)


def fit(y, X, pid, npatch, nb, rng):
    yc, Xc = center(y, pid, npatch), center(X, pid, npatch)
    if np.linalg.matrix_rank(Xc / np.linalg.norm(Xc, axis=0)) < X.shape[1]:
        raise np.linalg.LinAlgError("rank-deficient design")
    beta = np.linalg.lstsq(Xc, yc, rcond=None)[0]; res = yc - Xc @ beta
    # bootstrap over patches: resample patch indices, recompute the normal equations from per-patch sums
    k = X.shape[1]; A = np.zeros((npatch, k, k)); bvec = np.zeros((npatch, k))
    for a in range(k):
        bvec[:, a] = np.bincount(pid, Xc[:, a] * yc, npatch)
        for b in range(k):
            A[:, a, b] = np.bincount(pid, Xc[:, a] * Xc[:, b], npatch)
    draws = []
    for _ in range(nb):
        s = rng.integers(0, npatch, npatch); draws.append(np.linalg.solve(A[s].sum(0), bvec[s].sum(0)))
    se = np.std(draws, axis=0, ddof=1); sig = float(np.sqrt(np.mean(res ** 2)))
    Xs = Xc / np.linalg.norm(Xc, axis=0); cond = float(np.linalg.cond(Xs))
    return beta, se, sig, cond, Xc


def inflation(Xc_fixed, P, O, sw, pid, n, rng, m, grp):
    """Variance inflation of each term when every sweep's pose is free: ratio of the residual sums of squares of the
    term's column after projecting out the patch offsets, against after projecting out patch offsets and poses."""
    i = rng.choice(len(P), min(m, len(P)), replace=False); i.sort()
    sid = np.unique(sw[i], return_inverse=True)[1].ravel(); ns = sid.max() + 1; nn = n[pid[i]]; r = P[i] - O[i]
    rows = np.repeat(np.arange(len(i)), 6); cols = (sid[:, None] * 6 + np.arange(6)).ravel()
    vals = np.concatenate([nn, np.cross(r, nn)], 1).ravel()                # d y / d translation = n; d y / d omega = r x n
    Jp = csr_matrix((vals, (rows, cols)), shape=(len(i), 6 * ns))
    pp = np.unique(grp[i], return_inverse=True)[1].ravel()                 # offsets per patch and side, as the fit
    # Offsets are group indicators, so they are removed exactly by centring within groups (Frisch-Waugh-Lovell). The
    # centred pose columns have normal matrix N = Jp' Jp - sum_g v_g v_g' / m_g with v_g = Jp' 1_g, size 6 x sweeps,
    # solved densely by rank-revealing QR (the poses and offsets share gauge directions, so N is singular).
    # (The first version used LSQR on [Jh, Jp]; it took 40 s on the smoke and did not finish in 15 min on the full.)
    ng = int(pp.max() + 1); m_g = np.bincount(pp, minlength=ng).astype(float)
    Hc = csr_matrix((np.ones(len(i)), (pp, np.arange(len(i)))), shape=(ng, len(i)))
    V = (Hc @ Jp).T.tocsr() @ diags(1 / np.sqrt(m_g))                    # 6 ns x ng
    N = (Jp.T @ Jp).toarray() - (V @ V.T).toarray()
    X = Xc_fixed[i]; Xt = center(X, pp, ng); B = Jp.T @ Xt                 # Jp' x~ = Jp~' x~
    beta = sla.lstsq(N, B, lapack_driver="gelsy", check_finite=False)[0]
    out = [float((Xt[:, a] @ Xt[:, a]) / max(Xt[:, a] @ Xt[:, a] - B[:, a] @ beta[:, a], 1e-300)) for a in range(X.shape[1])]
    return out, int(len(i)), int(ns)


def main(runs, smoke):
    tag = "smoke" if smoke else "full"; out20 = Path(runs) / "ch20/obs" / tag; out = Path(runs) / "ch24/rangeerr" / tag
    out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(2400); nb = 50 if smoke else 200
    with RunRecord(out, dict(smoke=smoke, VOX=VOX, MINPTS=MINPTS, THICK=THICK, SPREAD=SPREAD, MAXINC=MAXINC, resamples=nb), []) as rec:
        P, Og, s = region_returns(runs, tag); N = len(P); log("returns", N)
        pid, n, c, vs = patches(P); on = pid >= 0
        y, X, rho, nu = design(P[on], Og[on], pid[on], n, c); grazing = np.abs(nu) < MAXINC; use = ~grazing
        C2 = dict(region=N, on_patches=int(use.sum()), grazing=int(grazing.sum()), off_patches=int((~on).sum()),
                  PASS=bool(int(use.sum()) + int(grazing.sum()) + int((~on).sum()) == N))
        pp = pid[on][use]; npatch = len(n); y, X, rho, nu = y[use], X[use], rho[use], nu[use]
        log("patches", vs, "returns used", len(y))
        gs = np.unique(pp * 2 + (nu > 0), return_inverse=True)[1].ravel(); ng = int(gs.max() + 1)   # one offset per patch and side
        X3c = center(X, gs, ng); sv = np.linalg.svd(X3c / np.linalg.norm(X3c, axis=0), compute_uv=False)
        rank3 = dict(rank=int(np.linalg.matrix_rank(X3c / np.linalg.norm(X3c, axis=0))), singular_values=sv.tolist(), condition_number=float(sv[0] / sv[-1]))
        try:
            g1 = np.random.default_rng(2401); t1 = np.array([-0.002, 0.02, 0.01])      # own generator: the draws below stay the published ones
            y1 = g1.normal(0, 0.01, npatch)[pp] + X @ t1 + g1.normal(0, 0.015, len(y)); e1, q1, *_ = fit(y1, X, gs, ng, nb, g1)
            C1 = dict(truth=t1.tolist(), estimate=e1.tolist(), se=q1.tolist(), PASS=bool(np.all(np.abs(e1 - t1) <= 3 * q1)))
        except np.linalg.LinAlgError as e:
            C1 = dict(error=str(e), PASS=False)
        X2 = X[:, :2]                                                     # kappa and b - c: the identifiable part
        beta, se, sig, cond, Xc = fit(y, X2, gs, ng, nb, rng)
        truth = np.array([-0.002, 0.02, 0.01]); h = rng.normal(0, 0.01, npatch)
        ys = h[pp] + X @ truth + rng.normal(0, 0.015, len(y)); b1, s1, *_ = fit(ys, X2, gs, ng, nb, rng)
        t2 = np.array([truth[0], truth[1] - truth[2]])
        C1b = dict(truth_kappa_b_minus_c=t2.tolist(), estimate=b1.tolist(), se=s1.tolist(), PASS=bool(np.all(np.abs(b1 - t2) <= 3 * s1)))
        from labs.ch24.diag_plane import planes                         # C1c: known answer through the whole pipeline
        n0 = n[pp]; Pu, Ou = P[on][use], Og[on][use]; P0 = Pu - ((n0 * (Pu - c[pp])).sum(1))[:, None] * n0
        r0 = np.linalg.norm(P0 - Ou, axis=1); u0 = (P0 - Ou) / r0[:, None]; cs = np.abs((n0 * u0).sum(1))
        P1 = P0 + (truth[0] * r0 + truth[1] + truth[2] * (1 / cs - 1) + rng.normal(0, 0.015, len(P0)))[:, None] * u0
        q = np.unique(pp, return_inverse=True)[1].ravel(); nq = int(q.max() + 1); n1, c1, *_ = planes(P1, q, nq)
        y1, X1, *_ = design(P1, Ou, q, n1, c1); q2 = np.unique(q * 2 + (X1[:, 1] > 0), return_inverse=True)[1].ravel()
        b3, s3, *_ = fit(y1, X1[:, :2], q2, int(q2.max() + 1), nb, rng)
        C1c = dict(truth_kappa_b_minus_c=t2.tolist(), estimate=b3.tolist(), se=s3.tolist(),
                   PASS=bool(abs(b3[0] - t2[0]) <= 3 * s3[0] and abs(b3[1] - t2[1]) <= 0.001))
        log("fits done; free-pose inflation")
        infl, nsamp, nsw = inflation(Xc, P[on][use], Og[on][use], s[on][use], pp, n, rng, 200_000 if smoke else 2_000_000, gs)
        log("inflation", infl)
        bands = {}
        for name, (a, b_) in {"2-4 m": (2, 4), "4-15 m": (4, 15), "15-25 m": (15, 25), "beyond 25 m": (25, 60)}.items():
            m = (rho >= a) & (rho < b_)
            if m.any():
                e = beta[0] * rho[m] + beta[1]                               # kappa rho + (b - c); the c / cos part is unknown
                bands[name] = dict(returns=int(m.sum()), predicted_median_without_c_over_cos_m=float(np.median(e)), chapter6_m=CH6.get(name))
        res = dict(returns=N, patches=vs, used=int(len(y)), offset_groups=ng, three_term_design=rank3, kappa=float(beta[0]), b_minus_c_m=float(beta[1]),
                   se=dict(kappa=float(se[0]), b_minus_c_m=float(se[1])), sigma_m=sig, condition_number_two_terms=cond,
                   answerable=bool(se[1] < 0.003), inflation_free_poses=dict(kappa=infl[0], b_minus_c=infl[1], returns=nsamp, sweeps=nsw),
                   predictions=dict(identifiable_fixed_three_terms=bool(rank3["condition_number"] < 100), inflated_free=bool(infl[0] > 10 and infl[1] > 10)),
                   bands=bands, C1=C1, C1b=C1b, C1c=C1c, C2=C2)
        res["PASS"] = bool(C1["PASS"] and C1b["PASS"] and C1c["PASS"] and C2["PASS"]); rec.extra["PASS"] = res["PASS"]
        (out / "rangeerr.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
