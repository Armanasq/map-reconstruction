"""Chapter 3: least squares, robust losses and RANSAC on a plane, synthetic and on a Keble wall.

    python -m labs.ch03.robust FIG_DIR RUN_DIR OUT_DIR [--smoke]

FIG_DIR is Chapter 1's fig/ (facade_points.npz, LiDAR returns in the façade frame), RUN_DIR its run (tls.npz).

Huber M-estimate of a plane (unit normal n, offset d, residual r = n.p - d, scale s, k = 1.345):
  IRLS    weighted total least squares, weights w = min(1, k s / |r|), repeated until the normal moves < 1e-13
  direct  BFGS with the analytic gradient on the Huber objective over (two angles of n, d), started from plain TLS
History: the first smoke run failed R1 on the wall (6.6e-6 rad). Cause test: BFGS with finite-difference gradients
stopped with 'precision loss' at a gradient of 0.015, and a Nelder-Mead restart from its end point reached the IRLS
answer to 1.5e-8 rad with a lower objective. The direct minimiser now uses the analytic gradient; R1 is unchanged.
The full run failed R2 (Huber offset 3.44 mm, 5.1 bound SD). Cause: the criterion was wrong, not the code. Huber bounds
an outlier's influence at k s but does not remove it; with one-sided outliers the influence function predicts a bias of
(m / n_in) k s / (2 Phi(k) - 1) = 3.64 mm for this set. R2 is kept as written and reported as failed.
The R3 prediction in brackets below (the Huber bias saturating near k s) was also wrong: at 50 % one-sided outliers the
capped pulls balance inside the outlier band, at 116 mm. R3 itself asks only for > 10 bound SD and holds.
Both start from the same plane near the answer and should reach the same minimum. The loss is convex in the residuals, but
a residual is not linear in a unit normal, so this is no guarantee: two crossing lines of points give two minima.

Wall patch (real data): chosen from the survey alone, before the LiDAR returns are looked at. The façade box of
Chapter 1 is cut into 0.5 m x 0.5 m cells in (a, h); a cell qualifies if it holds >= 100 survey points whose plane
fits with an RMS below 4 mm and a normal within 10 degrees of the b axis. Of those, the cell with the most LiDAR
returns is used. LiDAR returns within 0.5 m of the survey plane, inside the cell, are the data.
History: the first rule used 1 m cells and survey points within 0.6 m of b = 0, and no cell qualified. Cause test: in
that slab a 1 m cell takes in window recesses, buttresses and the doorway, so the RMS (20-250 mm) measured geometry,
not noise; only a 0.5 m strip at the top of the box was flat (1.6-1.9 mm). With 0.5 m cells and no slab, 41 cells
qualify. The rule uses only the survey, so changing it cannot favour any LiDAR result.

Criteria, written before running:
 R1 IRLS and direct minimisation agree: normals within 1e-6 rad, offsets within 1e-6 m, objectives within 1e-9
    (relative), on the synthetic set of R2 and on the wall patch.
 R2 synthetic, 1,000 points with 2 cm noise on z = 0 plus 10 % one-sided outliers (uniform 0.1-1 m in front): the Huber
    offset lies within 3 bound standard deviations of 0 (bound sigma / sqrt(N_inliers)), plain TLS does not (> 10).
 R3 synthetic as R2 with 50 % outliers: the Huber offset is off by more than 10 bound standard deviations (its bias
    saturates near k s, about 2.7 cm), while RANSAC (3 points, 5 cm threshold, 99.9 % confidence) followed by TLS on the
    inliers is within 3. This is a prediction from the influence function, not a property of the code.
Real-data results are measurements, not criteria: the angle between the LiDAR and survey normals, the offset, and the
residual distribution against a Gaussian of the same robust scale.
SMOKE (--smoke): the synthetic part unchanged (it is small), the wall with every 4th LiDAR return.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from recon3d.runrec import RunRecord

K = 1.345


def tls(p, w=None):
    w = np.ones(len(p)) if w is None else w
    c = (w[:, None] * p).sum(0) / w.sum(); n = np.linalg.svd(np.sqrt(w)[:, None] * (p - c), full_matrices=False)[2][-1]
    return n, float(n @ c)


def huber(r, s):
    a = np.abs(r) / s; return np.where(a <= K, 0.5 * a ** 2, K * a - 0.5 * K ** 2).sum()


def irls(p, s, n0=None):
    n, d = tls(p) if n0 is None else n0; it = 0
    for it in range(1, 500):
        r = p @ n - d; w = np.minimum(1.0, K * s / np.maximum(np.abs(r), 1e-300))
        n1, d1 = tls(p, w); n1 *= np.sign(n1 @ n)
        done = np.linalg.norm(n1 - n) < 1e-13; n, d = n1, d1
        if done: break
    return n, d, it


def ang(n):
    return np.array([np.arccos(np.clip(n[2], -1, 1)), np.arctan2(n[1], n[0])])


def unang(t):
    return np.array([np.sin(t[0]) * np.cos(t[1]), np.sin(t[0]) * np.sin(t[1]), np.cos(t[0])])


def direct(p, s, R):
    """BFGS in a frame where the start normal is +z, so the angles stay away from the pole singularity."""
    q = p @ R; f = lambda x: huber(q @ unang(x[:2]) - x[2], s)

    def grad(x):                                                             # analytic: finite differences stalled (History)
        t, ph = x[:2]; g = np.clip((q @ unang(x[:2]) - x[2]) / s, -K, K) / s
        dt = np.array([np.cos(t) * np.cos(ph), np.cos(t) * np.sin(ph), -np.sin(t)]); dp = np.array([-np.sin(t) * np.sin(ph), np.sin(t) * np.cos(ph), 0.0])
        return np.array([g @ (q @ dt), g @ (q @ dp), -g.sum()])
    n0, d0 = tls(q); x0 = np.r_[ang(n0 * np.sign(n0[2])), d0 * np.sign(n0[2])]
    x0 = np.r_[0.3, 0.0, x0[2]] if x0[0] < 1e-6 else x0                          # move off the pole
    o = minimize(f, x0, jac=grad, method="BFGS", options=dict(gtol=1e-10, maxiter=10000))
    return R @ unang(o.x[:2]), o.x[2], o


def compare(p, s):
    ni, di, it = irls(p, s)
    a = np.eye(3)[np.argmin(np.abs(ni))]; e1 = np.cross(ni, a); e1 /= np.linalg.norm(e1); e2 = np.cross(ni, e1)
    R = np.c_[e1, e2, ni]
    nd, dd, o = direct(p, s, R); sg = np.sign(nd @ ni); nd, dd = nd * sg, float(o.x[2]) * sg       # frame with ni as third axis
    fi, fd = huber(p @ ni - di, s), huber(p @ nd - dd, s)
    return dict(irls_iterations=it, bfgs_iterations=int(o.nit), angle_rad=float(np.arccos(np.clip(ni @ nd, -1, 1))),
                offset_diff_m=abs(di - dd), objective_rel_diff=abs(fi - fd) / fi,
                PASS=bool(np.arccos(np.clip(ni @ nd, -1, 1)) < 1e-6 and abs(di - dd) < 1e-6 and abs(fi - fd) / fi < 1e-9)), (ni, di)


def ransac(p, thr=0.05, conf=0.999, rng=None):
    best, n_iter, it = None, 1000, 0
    while it < n_iter:
        it += 1; i = rng.choice(len(p), 3, replace=False); n = np.cross(p[i[1]] - p[i[0]], p[i[2]] - p[i[0]])
        if np.linalg.norm(n) < 1e-12: continue
        n /= np.linalg.norm(n); m = np.abs((p - p[i[0]]) @ n) < thr
        if best is None or m.sum() > best.sum():
            best = m; frac = m.mean(); n_iter = min(1000, int(np.ceil(np.log(1 - conf) / min(np.log(1 - frac ** 3 + 1e-12), -1e-12))))   # a share below 1e-4 must not end the search
    return tls(p[best]) + (int(best.sum()), it)


def synthetic(frac, rng, n=1000, sigma=0.02):
    m = int(round(frac * n)); q = np.c_[rng.uniform(-1, 1, (n, 2)), rng.normal(0, sigma, n)]
    q[:m, 2] = rng.uniform(0.1, 1.0, m)
    return q, n - m


def main(fig, run, out, smoke):
    rng = np.random.default_rng(7); cfg = dict(k=K, synthetic=dict(n=1000, sigma=0.02, outliers=[0.1, 0.5]), cell_m=0.5,
                                               survey_rms_max=0.004, max_tilt_deg=10, slab_m=0.5, ransac=dict(thr=0.05, conf=0.999), smoke=smoke)
    out = Path(out) / ("smoke" if smoke else "full"); fig, run = Path(fig), Path(run)
    with RunRecord(out, cfg, [fig / "facade_points.npz", run / "tls.npz"]) as rec:
        res = {}
        for name, frac in (("R2", 0.1), ("R3", 0.5)):
            q, nin = synthetic(frac, rng); sd = 0.02 / np.sqrt(nin)
            r1, (nh, dh) = compare(q, 0.02); nh_s = np.sign(nh[2]); off_h = dh * nh_s
            n0, d0 = tls(q); off_t = d0 * np.sign(n0[2])
            nr, dr, ninl, it = ransac(q, rng=rng); off_r = dr * np.sign(nr[2])
            res[name] = dict(outlier_fraction=frac, bound_sd_m=sd, huber_offset_m=off_h, tls_offset_m=off_t, ransac_offset_m=off_r,
                             ransac_inliers=ninl, ransac_iterations=it, R1=r1)
        res["R2"]["PASS"] = bool(abs(res["R2"]["huber_offset_m"]) < 3 * res["R2"]["bound_sd_m"] and abs(res["R2"]["tls_offset_m"]) > 10 * res["R2"]["bound_sd_m"])
        res["R3"]["PASS"] = bool(abs(res["R3"]["huber_offset_m"]) > 10 * res["R3"]["bound_sd_m"] and abs(res["R3"]["ransac_offset_m"]) < 3 * res["R3"]["bound_sd_m"])
        # the wall
        from labs.ch01.facade import to_frame
        t = np.load(run / "tls.npz"); off = t["offset"]; sv = to_frame(t["xyz"].astype(np.float64) + off, off)
        sv = sv[(np.abs(sv[:, 0]) < 4) & (sv[:, 2] > 0) & (sv[:, 2] < 8.5) & (sv[:, 1] > -1.5) & (sv[:, 1] < 4)]
        li = np.load(fig / "facade_points.npz")["xyz"].astype(np.float64)
        if smoke: li = li[::4]
        cells = []
        C = 0.5
        for a0 in np.arange(-4, 4, C):
            for h0 in np.arange(0, 8.5, C):
                m = (sv[:, 0] >= a0) & (sv[:, 0] < a0 + C) & (sv[:, 2] >= h0) & (sv[:, 2] < h0 + C)
                if m.sum() < 100: continue
                n, d = tls(sv[m]); n *= np.sign(n[1]); d = float(n @ sv[m].mean(0)); rms = float(np.sqrt(np.mean((sv[m] @ n - d) ** 2)))
                if rms < 0.004 and n[1] > np.cos(np.radians(10)):
                    ml = (li[:, 0] >= a0) & (li[:, 0] < a0 + C) & (li[:, 2] >= h0) & (li[:, 2] < h0 + C) & (np.abs(li @ n - d) < 0.5)
                    cells.append(dict(a0=float(a0), h0=float(h0), n_survey=int(m.sum()), survey_rms_m=rms, n_lidar=int(ml.sum()), normal=n.tolist(), d=d))
        c = max(cells, key=lambda x: x["n_lidar"]); n_s, d_s = np.array(c["normal"]), c["d"]
        ml = (li[:, 0] >= c["a0"]) & (li[:, 0] < c["a0"] + C) & (li[:, 2] >= c["h0"]) & (li[:, 2] < c["h0"] + C) & (np.abs(li @ n_s - d_s) < 0.5)
        P = li[ml]; r = P @ n_s - d_s
        mad = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        n_l, d_l = tls(P); n_l *= np.sign(n_l @ n_s)
        cen = P.mean(0); uv = (P - cen) - np.outer((P - cen) @ n_s, n_s)
        e1 = np.cross(n_s, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n_s, e1)
        crb_sd = mad / np.sqrt(np.array([((uv @ e1) ** 2).sum(), ((uv @ e2) ** 2).sum()]))
        rw, (n_h, d_h) = compare(P, mad)
        hist_edges = np.arange(-0.30, 0.3001, 0.01); hist = np.histogram(r, hist_edges)[0]
        z = np.abs(r - np.median(r)) / mad
        res["wall"] = dict(cells_qualifying=len(cells), cell=c, n_returns=int(len(P)), residual_median_m=float(np.median(r)),
                           residual_sd_mad_m=mad, residual_sd_m=float(r.std()), share_beyond_3mad=float((z > 3).mean()), gaussian_share_beyond_3=0.0027,
                           share_beyond_5mad=float((z > 5).mean()),
                           tls_angle_to_survey_deg=float(np.degrees(np.arccos(np.clip(n_l @ n_s, -1, 1)))),
                           huber_angle_to_survey_deg=float(np.degrees(np.arccos(np.clip(abs(n_h @ n_s), -1, 1)))),
                           crb_sd_deg=np.degrees(crb_sd).tolist(),
                           residual_mean_m=float(r.mean()),
                           R1=rw, hist=dict(edges_m=hist_edges.round(3).tolist(), counts=hist.tolist()))
        res["R1"] = dict(PASS=bool(res["R2"]["R1"]["PASS"] and res["R3"]["R1"]["PASS"] and rw["PASS"]))
        res["PASS"] = bool(res["R1"]["PASS"] and res["R2"]["PASS"] and res["R3"]["PASS"]); rec.extra["PASS"] = res["PASS"]
        (out / "robust.json").write_text(json.dumps(res, indent=1))
    w = res["wall"]
    print("PASS", res["PASS"], "R1", res["R1"]["PASS"], "R2", res["R2"]["PASS"], "R3", res["R3"]["PASS"])
    for k in ("R2", "R3"):
        x = res[k]; print(k, {a: (round(b, 5) if isinstance(b, float) else b) for a, b in x.items() if a != "R1"}, x["R1"])
    print("wall", {a: (round(b, 5) if isinstance(b, float) else b) for a, b in w.items() if a not in ("hist", "cell", "R1")}, w["cell"]["a0"], w["cell"]["h0"], w["cell"]["survey_rms_m"], w["R1"])


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], a[1], a[2], "--smoke" in sys.argv)
