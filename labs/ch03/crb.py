"""Chapter 3: a plane fitted by total least squares against the Cramér-Rao bound, and what conditioning does to it.

    python -m labs.ch03.crb OUT_DIR [--smoke]

Model: N points with true in-plane positions (u, w) uniform on a patch of L x (aspect L) on the plane z = 0, each seen
with isotropic Gaussian noise sigma in all three axes. The in-plane positions are unknown nuisance parameters, so only
the noise along the normal informs the plane. For the tilt of the normal about each in-plane axis the bound is
    var(tilt_u) >= sigma^2 / sum_i (u_i - mean u)^2,
evaluated on the realised positions of each trial (no asymptotic expression involved). The estimator is total least
squares: the normal is the right singular vector of the centred points with the smallest singular value.

Criteria, written before running:
 C1 the Monte Carlo variance of each tilt over M trials divided by the mean bound lies in [0.9, 1.1] for
    N = 30, 100, 1000, 10000 on a square patch (L = 2 m, sigma = 2 cm). With M = 4000 the variance itself has a relative
    standard error of sqrt(2/M) = 2.2 %, so the band is about four standard errors wide.
 C2 conditioning: on strips of aspect 0.1 and 0.05 (N = 1000, sigma = 5 mm) the ratio for the tilt about the long
    axis stays in [0.9, 1.1] while the bound itself grows as 1/aspect^2 (factor 100 and 400 against the square, within
    10 %). The condition number of the 3 x 3 scatter matrix is reported.
    Revised before the first run: the first form used sigma = 2 cm and aspect 0.01, a strip 2 cm wide. There the noise
    is as wide as the strip and the small-noise bound no longer describes any estimator (the errors-in-variables factor
    1 + sigma^2 / var(w) is about 13). That case is kept as a reported row, 'breakdown', with no criterion.
 C3 negative control: ordinary least squares, z regressed on (u, w), on a plane tilted by 60 degrees has a mean tilt
    error (bias) larger than five Monte Carlo standard errors, while total least squares does not (|bias| < 3 SE).
SMOKE (--smoke): M = 400 trials, N = 100 and 1000 only, band [0.75, 1.25] (relative SE 7 %).
"""
import json, sys
from pathlib import Path
import numpy as np
from recon3d.runrec import RunRecord


def tls_normal(p):
    c = p - p.mean(0); return np.linalg.svd(c, full_matrices=False)[2][-1]


def trial(rng, n, L, aspect, sigma, tilt_deg=0.0):
    uw = np.c_[rng.uniform(-L / 2, L / 2, n), rng.uniform(-aspect * L / 2, aspect * L / 2, n)]
    t = np.radians(tilt_deg); R = np.array([[np.cos(t), 0, -np.sin(t)], [0, 1, 0], [np.sin(t), 0, np.cos(t)]])
    q = np.c_[uw, np.zeros(n)] @ R.T                                   # true points on the tilted plane
    p = q + rng.normal(0, sigma, q.shape)
    nrm = tls_normal(p); nrm *= np.sign(nrm @ R[:, 2])
    local = R.T @ nrm                                                   # normal in the plane's own frame
    bound = sigma ** 2 / np.array([((uw[:, 0] - uw[:, 0].mean()) ** 2).sum(), ((uw[:, 1] - uw[:, 1].mean()) ** 2).sum()])
    A = np.c_[p[:, 0], p[:, 1], np.ones(n)]; ab = np.linalg.lstsq(A, p[:, 2], rcond=None)[0]
    ols = np.array([-ab[0], -ab[1], 1.0]); ols /= np.linalg.norm(ols); ols_local = R.T @ ols
    ev = np.sort(np.linalg.eigvalsh(np.cov(p.T)))[::-1]                 # in-plane spread ratio governs the tilt
    return np.array([-local[0], -local[1]]), bound, ev[0] / ev[1], np.array([-ols_local[0], -ols_local[1]])


def run(n, aspect, M, sigma=0.02, L=2.0, tilt=0.0, seed=1):
    rng = np.random.default_rng(seed + n + int(aspect * 1000) + int(tilt))
    T, B, K, O = zip(*(trial(rng, n, L, aspect, sigma, tilt) for _ in range(M)))
    T, B, O = np.array(T), np.array(B), np.array(O)
    var = T.var(0); mb = B.mean(0)
    return dict(n=n, aspect=aspect, tilt_deg=tilt, M=M, var_tilt=var.tolist(), mean_bound=mb.tolist(), ratio=(var / mb).tolist(),
                cond=float(np.median(K)), bias_tls_rad=T.mean(0).tolist(), se_tls_rad=(T.std(0) / np.sqrt(M)).tolist(),
                bias_ols_rad=O.mean(0).tolist(), se_ols_rad=(O.std(0) / np.sqrt(M)).tolist())


def main(out, smoke):
    M = 400 if smoke else 4000; lo, hi = (0.75, 1.25) if smoke else (0.9, 1.1)
    Ns = (100, 1000) if smoke else (30, 100, 1000, 10000)
    cfg = dict(M=M, Ns=list(Ns), sigma=0.02, L=2.0, band=[lo, hi], aspects=[1.0, 0.1, 0.05], sigma_c2=0.005, tilt_ols=60.0)
    out = Path(out) / ("smoke" if smoke else "full")
    with RunRecord(out, cfg) as rec:
        c1 = [run(n, 1.0, M) for n in Ns]
        c2 = [run(1000, a, M, sigma=0.005) for a in (1.0, 0.1, 0.05)]
        brk = run(1000, 0.01, M)
        c3 = run(1000, 1.0, M, tilt=60.0)
        ok1 = all(lo <= r for x in c1 for r in x["ratio"])  and all(r <= hi for x in c1 for r in x["ratio"])
        growth = [c2[i]["mean_bound"][1] / c2[0]["mean_bound"][1] for i in (1, 2)]
        ok2 = all(lo <= x["ratio"][1] <= hi for x in c2) and abs(growth[0] / 100 - 1) <= 0.1 and abs(growth[1] / 400 - 1) <= 0.1
        ols_z = abs(c3["bias_ols_rad"][0]) / c3["se_ols_rad"][0]; tls_z = abs(c3["bias_tls_rad"][0]) / c3["se_tls_rad"][0]
        ok3 = ols_z > 5 and tls_z < 3
        res = dict(cfg, C1=dict(rows=c1, PASS=bool(ok1)), C2=dict(rows=c2, bound_growth=growth, PASS=bool(ok2)), breakdown=brk,
                   C3=dict(row=c3, ols_bias_in_se=ols_z, tls_bias_in_se=tls_z, PASS=bool(ok3)))
        res["PASS"] = bool(ok1 and ok2 and ok3); rec.extra["PASS"] = res["PASS"]
        (out / "crb.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v["PASS"] if isinstance(v, dict) and "PASS" in v else v) for k, v in res.items() if k.startswith("C") or k == "PASS"}))
    for x in c1 + c2 + [brk]: print(f'N={x["n"]:6d} aspect={x["aspect"]:5.2f} ratio={x["ratio"][0]:.3f},{x["ratio"][1]:.3f} cond={x["cond"]:.3g} bound_u={x["mean_bound"][1]:.3g}')
    print(f'C3 tilt 60: OLS bias {np.degrees(c3["bias_ols_rad"][0]):.4f} deg ({ols_z:.1f} SE), TLS bias {np.degrees(c3["bias_tls_rad"][0]):.5f} deg ({tls_z:.1f} SE)')


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
