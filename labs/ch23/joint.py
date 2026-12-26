"""Chapter 23: standard errors with every other parameter free, and the fits judged with them.

    python -W error -m labs.ch23.joint OUT_JSON SEED FIT.npz [FIT.npz ...]      (small scene of that seed)

batch.py takes an element's error from the 3 x 3 information of that element, every other element and every shared
parameter held at the truth, and the shared ones from a regression with the offsets held. Here the information is one
matrix over all elements that exist and the six shared parameters: the outer products of the per-firing gradients at the
true parameters, existence known (the event probabilities of a firing given z are exact, so the sum over firings is the
usual estimate of the Fisher information). Inverting it gives each error with the others free. So that a direction the
data do not determine shows as a large error and not as a singular matrix, each parameter gets a wide Gaussian prior:
standard deviation 1 m for offsets, b and c, 100 for log backscatter and logit transmittance, 1 for the other shared ones.

Two sets of parameters:
 all    every d_j, ln beta_j, logit t_j and kappa, b, c, sigma, pf, pc
 apparent   the mean range (1 + kappa)(h - d_j)/cos + b + c(1/cos - 1) is unchanged when b and c grow by x and every
        d_j by x/(1 + kappa). With c held at its true value the free ones are the apparent offsets
        d'_j = d_j - (c - c_true)/(1 + kappa) and b' = b - (c - c_true); the errors are those without the column of c

Limits below which a parameter counts as determined, fixed before the first run: offsets, b, c 5 mm (the scale of a
systematic effect used in this course), ln beta 1, logit t 1, kappa 0.001, sigma 3 mm, pf and pc 0.01 (the limits of G4).

Known answers, written before the first run:
 J0a the sums of the per-firing gradients equal the gradients of the E-pass for d, ln beta, logit t, kappa, b, c to 1e-9
     relative, and the ones for sigma, pf, pc equal central differences of the bound (step 1e-6) to 1e-4 relative
 J0b the 3 x 3 blocks of the matrix equal the E-pass's blocks B to 1e-9 relative
 J0c the change that leaves every mean range alone (above) has less than 1e-3 of the information that c alone has

Rules, written before the first run:
 Step 1. "A perfect search would be enough for the old checks" if the fit of the present code started at the truth passes
     B3 and B4 on the small scene. (The run is batch.py's own; nothing is judged here.)
 J1  report how many of the parameters behind B3 and B4 are determined with all others free, for both sets
 J2  "the miss of the incidence term is inside its joint error" if |c_fit - c_true| <= 3 joint se in the set "all"
 New checks, which do not replace B3 and B4 (those keep their definition and result):
 B3J on the elements B3 uses, among those determined in the set "apparent", at least 30 of each kind: the number outside 3
     joint se is at most the 99.9 % quantile of a binomial with probability 0.0027 (6 of 576), and existence is right for 95 %
 B4J kappa, b', sigma (corrected divisor), pf and pc within 3 joint se of the set "apparent"
 A failure of B3J on a fit from the true start says that the errors are still too small or the estimates biased, whatever
 the search does.
"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from scipy.stats import binom
from labs.ch23 import batch as B, fast as F, quick as Q

NS = 6                                                                     # kappa, b, c, sigma, pf, pc
SHARED = ("kap", "off", "cinc", "sig", "pf", "pc")
LIMIT = dict(d=0.005, lb=1.0, lt=1.0, kap=0.001, off=0.005, cinc=0.005, sig=0.003, pf=0.01, pc=0.01)
PRIOR = dict(d=1.0, lb=100.0, lt=100.0, kap=1.0, off=1.0, cinc=1.0, sig=1.0, pf=1.0, pc=1.0)


@njit(nogil=True, cache=True)
def _scores(st, js, msk, s, r, dd, cs, oc, o1, o2, lb, lt, eps, gl, out):
    M = F.MMAX; Gz = np.zeros((1 << M, 3 * M + 3)); Ez = np.zeros((1 << M, 2)); Xz = np.zeros((1 << M, 14)); lp = np.zeros(1 << M)
    kap, off, cinc, sig, pf, pc = gl[0], gl[1], gl[2], gl[3], gl[4], gl[5]; bb = (kap, off, cinc)
    for f in range(len(st) - 1):
        a, b = st[f], st[f + 1]; m = b - a
        if m > M:
            continue
        F.firing_nb(m, js[a:b], msk[a:b], s[a:b], r[a:b], dd[a:b], cs[a:b], oc[f], o1[f], o2[f], lb, lt, gl, True, lp, Gz, Ez, Xz)
        for z in range(1 << m):
            q = 1.0
            for e in range(m):
                q *= eps[js[a + e]] if (z >> e) & 1 else 1 - eps[js[a + e]]
            if q == 0 or lp[z] == -np.inf:
                continue
            for k in range(3 * m):
                out[f, k] += q * Gz[z, k]
            for k in range(3):
                out[f, 3 * M + k] += q * Gz[z, 3 * m + k]
            rss = Xz[z, 12]
            for x in range(3):
                rss -= 2 * bb[x] * Xz[z, 9 + x]
                for y in range(3):
                    rss += bb[x] * bb[y] * Xz[z, 3 * x + y]
            out[f, 3 * M + 3] += q * (rss / sig ** 3 - Xz[z, 13] / sig)
            out[f, 3 * M + 4] += q * (Ez[z, 0] / pf - (1 - Ez[z, 0]) / (1 - pf))
            out[f, 3 * M + 5] += q * (Ez[z, 1] / pc - (1 - Ez[z, 1]) / (1 - pc))


def scores(pool, th, eps, nchunk=64):
    """Per-firing gradients as a sparse matrix, firings x (3 per element, then the six shared parameters)."""
    c = Q._scene(); n = len(B.G["obs"]); nE = len(th["d"]); M = F.MMAX; cuts = np.linspace(0, n, nchunk + 1).astype(int); gl = np.array([th[k] for k in SHARED], float)

    def one(ab):
        a, b = ab; st, js, *X = Q.cross(a, b, th["d"]); out = np.zeros((b - a, 3 * M + NS))
        _scores(st, js, *X, c["oc"][a:b], c["o1"][a:b], c["o2"][a:b], th["lb"], th["lt"], eps, gl, out)
        m = np.diff(st); f = np.repeat(np.arange(b - a), m); e = np.arange(len(js)) - st[f]; ok = m[f] <= M; f, e, j = f[ok], e[ok], js[ok]
        rows = [np.repeat(f, 3), np.repeat(np.arange(b - a), NS)]; cols = [(3 * j[:, None] + np.arange(3)).ravel(), np.tile(3 * nE + np.arange(NS), b - a)]
        vals = [out[f[:, None], 3 * e[:, None] + np.arange(3)].ravel(), out[:, 3 * M:].ravel()]
        return np.concatenate(rows) + a, np.concatenate(cols), np.concatenate(vals)
    R, C, V = (np.concatenate(x) for x in zip(*pool.map(one, zip(cuts[:-1], cuts[1:]))))
    A = coo_matrix((V, (R, C)), shape=(n, 3 * nE + NS)).tocsr(); A.eliminate_zeros(); return A


def names(nE):
    return np.array(["d", "lb", "lt"] * nE + list(SHARED))


def covariance(J, drop=()):
    """Inverse of (J'J + prior) over the parameters with any information, those in `drop` held fixed. Returns the indices
    kept and their covariance."""
    nm = names((J.shape[1] - NS) // 3); H = (J.T @ J).tocsc(); keep = np.nonzero((H.diagonal() > 0) & ~np.isin(nm, drop))[0]
    A = H[keep][:, keep].toarray(); A[np.diag_indices_from(A)] += np.array([PRIOR[k] ** -2 for k in nm[keep]])
    s = 1 / np.sqrt(np.diag(A)); lam, V = np.linalg.eigh(A * s[:, None] * s[None]); lam = np.maximum(lam, 1e-15)      # rounding can turn a prior-only direction negative
    return keep, ((V / lam) @ V.T) * s[:, None] * s[None]


def errors(J, drop=()):
    keep, C = covariance(J, drop); se = np.full(J.shape[1], np.inf); se[keep] = np.sqrt(np.diag(C)); return se


def judge(th, eps, th0, z, reach, sep, sea, S):
    """The fit's misses in joint errors; sep, sea: errors of the sets "apparent" and "all"."""
    nE = len(z); well = (reach >= 20) & z; w = (th["cinc"] - th0["cinc"]); out = {}
    est = dict(d=th["d"] - w / (1 + th["kap"]), lb=th["lb"], lt=th["lt"]); ok3 = True
    for c, k in enumerate(("d", "lb", "lt")):
        s = sep[3 * np.arange(nE) + c]; det = well & (s < LIMIT[k]); e = (est[k] - th0[k])[det] / s[det]; n = int(det.sum()); bad = int((np.abs(e) > 3).sum()); q = int(binom.ppf(0.999, n, 0.0027)) if n else 0
        out[k] = dict(determined=n, of=int(well.sum()), outside_3se=bad, allowed=q, within_1se=float((np.abs(e) <= 1).mean()) if n else None, median_z=float(np.median(e)) if n else None, PASS=bool(n >= 30 and bad <= q))
        ok3 &= out[k]["PASS"]
    ex = float(((eps > 0.5) == z)[reach >= 20].mean()); p = B.spent(S, th["sig"]); sig = th["sig"] * np.sqrt(S["sw"] / (S["sw"] - p))
    B3J = dict(**out, existence=ex, PASS=bool(ok3 and ex >= 0.95)); g = dict(kap=th["kap"], off=th["off"] - w, sig=sig, pf=th["pf"], pc=th["pc"])
    vals = {k: dict(miss=float(v - th0[k]), se=float(sep[3 * nE + SHARED.index(k)]), in_se=float((v - th0[k]) / sep[3 * nE + SHARED.index(k)])) for k, v in g.items()}
    ci = float(sea[3 * nE + 2]); return dict(B3J=B3J, B4J=dict(values=vals, PASS=bool(all(abs(v["in_se"]) <= 3 for v in vals.values()))), J2=dict(miss_mm=1e3 * float(w), joint_se_mm=1e3 * ci, inside=bool(abs(w) <= 3 * ci)))


def main(out, seed, fits):
    P, tr, pl, th, obs = Q.small_scene(int(seed)); nE = len(pl); z = tr["z"]; ez = z.astype(float); res = dict(seed=int(seed))
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "8"))) as pool:
        S = Q.epass(pool, th, ez, True, 64); J = scores(pool, th, ez); reach = S["reach"]; well = (reach >= 20) & z
        g = np.asarray(J.sum(0)).ravel(); a = np.concatenate([S["g"].ravel(), S["gg"]]); r1 = float(np.max(np.abs(g[:3 * nE + 3] - a) / np.maximum(np.abs(a), 1e-3)))
        num = {}
        for k in ("sig", "pf", "pc"):
            L = [Q.epass(pool, dict(th, **{k: th[k] + s}), ez, False, 64)["L"] for s in (1e-6, -1e-6)]; num[k] = (L[0] - L[1]) / 2e-6
        r2 = {k: float(abs(g[3 * nE + SHARED.index(k)] - v) / abs(v)) for k, v in num.items()}
        H = (J.T @ J).tocsr(); r3 = 0.0
        for j in np.nonzero(well)[0]:
            b = H[3 * j:3 * j + 3, 3 * j:3 * j + 3].toarray(); r3 = max(r3, float(np.max(np.abs(b - S["B"][j])) / np.max(np.abs(b))))
        v = np.zeros(3 * nE + NS); v[0:3 * nE:3] = 1 / (1 + th["kap"]); v[3 * nE + 1] = v[3 * nE + 2] = 1.0; q0 = float((J @ v) @ (J @ v)); qc = float(H[3 * nE + 2, 3 * nE + 2])
        res["J0"] = dict(gradient_rel=r1, shared_rel=r2, blocks_rel=r3, null_direction_share=q0 / qc, PASS=bool(r1 < 1e-9 and max(r2.values()) < 1e-4 and r3 < 1e-9 and q0 / qc < 1e-3))
        print("J0", res["J0"], flush=True)
        sets = dict(all=errors(J), apparent=errors(J, ("cinc",))); cond = np.full(3 * nE, np.inf); nm = names(nE)
        for j in np.nonzero(well)[0]:
            k = np.nonzero(np.diag(S["B"][j]) > 0)[0]
            if len(k):
                cond[3 * j + k] = B.se_informative(S["B"][j][np.ix_(k, k)])
        res["J1"] = {}
        for s, se in sets.items():
            t = {}
            for c, k in enumerate(("d", "lb", "lt")):
                e, c0 = se[c:3 * nE:3], cond[c::3]; f = well & np.isfinite(c0)
                t[k] = dict(determined=int((well & (e < LIMIT[k])).sum()), determined_conditional=int((well & (c0 < LIMIT[k])).sum()), of=int(well.sum()), median_ratio_to_conditional=float(np.median(e[f] / c0[f])),
                            by_material={P[i]["name"]: [int((well & (pl == i) & (e < LIMIT[k])).sum()), int((well & (pl == i)).sum()), float(np.median(e[well & (pl == i)])) if (well & (pl == i)).any() else None] for i in range(len(P))})
            t.update({k: dict(se=float(se[3 * nE + i]), determined=bool(se[3 * nE + i] < LIMIT[k])) for i, k in enumerate(SHARED)}); res["J1"][s] = t
        np.savez_compressed(Path(out).with_suffix(".npz"), all=sets["all"], apparent=sets["apparent"], conditional=cond, reach=reach, z=z, pl=pl); res["fits"] = {}
        res["truth_bound"] = float(S["L"] + B.prior_entropy(np.where(z, 1 - 1e-16, 1e-300)))
        for f in fits:
            y = np.load(f); eps = y["eps"]; t = {k: (y[k] if y[k].ndim else float(y[k])) for k in y.files if k != "eps"}; Sf = Q.epass(pool, t, eps, True, 64)
            res["fits"][f.split("/")[-2] + "/" + Path(f).stem] = dict(bound=float(Sf["L"] + B.prior_entropy(eps)), **judge(t, eps, th, z, reach, sets["apparent"], sets["all"], Sf))
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
