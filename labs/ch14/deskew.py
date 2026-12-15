"""Chapter 14 lab: de-skewing every sweep of Keble College 04, the error of each approximation, a choice made without the
survey, and one validation against it.

    python -m labs.ch14.deskew OUT_DIR [--smoke]

Returns: 1-60 m, identical dual-return copies removed (Chapter 12). Each method maps the same returns to the world frame
with poses from the reference trajectory (gt-tum.txt, 20 Hz, slerp and linear interpolation):
  single   one pose, at the sweep's median return time (the uncorrected control)
  binsK    returns cut into K equal time bins, each with the pose at its bin's centre, K = 2, 5, 10, 25
  cv       constant velocity: the pose interpolated between the poses at the sweep's first and last return
  point    the pose at each return's own time
  late50   point with every timestamp 50 ms late (a control that must score worse)

Measures without the survey (14.4):
  A  displacement of each method from point, per return, by range band, over every covered sweep
  B  consistency of consecutive sweeps: median distance from the returns of sweep i+1 to those of sweep i, 1-20 m
  C  agreement with the dataset's own de-skewed clouds (processed/vilens-slam/undist-clouds.zip, 724 clouds). Each is
     one raw sweep de-skewed by VILENS with its own odometry and written in the base frame at the cloud's time stamp;
     this was found on three clouds (100, 300, 500) before the check below was written, where point gave median
     nearest-neighbour distances of 2.9, 11.8 and 2.4 mm and the neighbouring sweeps 65-95 mm
Decision rule, written before running: the setting for later chapters is the method with the lowest median in both B
and C. If B and C disagree, point.

Validation against the survey (14.5), once, after the decision is written to decision.json: maps from every 20th
covered sweep, one per method single, cv, point, late50, the same returns in each, no voxel filter. Distance of each
return to the survey (Keble College, 1 cm), by range band. Paired block bootstrap over 10 m squares (Chapter 13).

Checks, written before running:
 D0 known answer (analytic): a synthetic sweep of a wall seen from a base moving at 1.2 m/s and turning at 45 deg/s.
    point recovers every wall point to 1e-9 m (slerp and linear interpolation are exact for constant rates)
 D2 independent pipeline: over the VILENS clouds, the median of point's median distances is at most 10 mm, and point
    is closer to VILENS than single on at least 90 % of clouds
 V1 the chosen method's precision at 5 cm exceeds single's by more than 1.96 bootstrap standard errors of the paired
    difference
 V2 the chosen method's precision at 5 cm exceeds late50's by more than 1.96 standard errors of the paired difference
The common input format (14.6), sweep_grid(): one sweep as the QT64's firing grid, 64 rings x 600 columns x 2
echoes, empty slots kept. A return's column is its azimuth on the 0.6 deg grid with its ring's phase removed (Chapter 11).
Every slot, empty or not, gets a time from the time model described under History below, a
sensor origin from the pose at that time, and a beam direction from the column's azimuth and the ring's median
elevation in the sweep. Occupied slots also carry the de-skewed point and range of each echo.
 G1 (reproduction of Chapter 11, every sweep): the grid holds 396,712,789 returns in 198,357,993 occupied slots, and
    no slot holds more than two returns
 G2 (the model of empty slots, tested where the answer is known): over occupied slots, the modelled beam direction is
    within 0.1 deg of the first echo's direction, and the modelled time within 0.2 ms of the first echo's time, for 99 %
    of slots. The time is tested out of sample: the model is fitted on a random half of the slots and scored on the other
History. The first smoke run failed G2: the 99th percentile time error was over 1 ms (direction 0.008 deg). The time
model was a straight line of time against azimuth with one start azimuth. Cause tests on sweeps 1000, 3000, 5000 and
6000 (labs/ch14/diag_g2.py) found four things the model left out. The head turns clockwise (-3,700 deg/s). Each ring
has its own time offset at a given azimuth, -2.3 to +2.8 ms, so each ring's sweep starts at its own azimuth and the
seam moves by up to 10 deg between rings. The rotation rate varies within a sweep, a smooth error of up to 0.3 ms
against a straight line. And the time stamps step once per pair of columns: two neighbouring columns of a ring carry
the same pair of stamps, T and T + 0.1667 ms, so the two returns of a slot are not stamped with the firing time to
better than about 0.3 ms. The model now uses the earliest return per slot, a piecewise-linear curve with 7 knots and an
offset per ring, and places each ring's seam from its own offset. The criterion is unchanged; the out-of-sample scoring
was added with the new model.
Writes deskew.json and decision.json. SMOKE (--smoke): 20 consecutive covered sweeps, 10 VILENS clouds, 200 resamples.
"""
import json, re, sys, zipfile
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord
from labs.ch13.floor import blocks, boot

METHODS = ("single", "bins2", "bins5", "bins10", "bins25", "cv", "point")
BANDS = (1, 5, 10, 20, 40, 60)
EDGES = np.r_[0, np.logspace(-6, 1, 701)]                    # displacement histogram, metres
TAU = 0.05


def world(p, t, ts, T, method):
    """World coordinates of returns p (sensor frame) taken at times t, with the poses of one method."""
    if method == "single":
        tq = np.full_like(t, np.median(t))
    elif method.startswith("bins"):
        K = int(method[4:]); e = np.linspace(t.min(), t.max(), K + 1)
        b = np.clip(np.searchsorted(e, t, "right") - 1, 0, K - 1); tq = (e[b] + e[b + 1]) / 2
    elif method == "cv":
        t0, t1 = t.min(), t.max()
        G = S.interp(np.array([t0, t1]), S.interp(ts, T, [t0, t1]), t, max_gap=1.0) @ S.T_BASE_LIDAR
        return np.einsum("nij,nj->ni", G[:, :3, :3], p) + G[:, :3, 3]
    elif method == "point":
        tq = t
    elif method == "late50":
        tq = t + 0.05
    G = S.interp(ts, T, tq) @ S.T_BASE_LIDAR
    return np.einsum("nij,nj->ni", G[:, :3, :3], p) + G[:, :3, 3]


def returns(a):
    a = a[~S.dual_duplicate_mask(a)]; p = xyz(a).astype(np.float64); r = np.linalg.norm(p, axis=1)
    k = np.isfinite(r) & (r >= 1) & (r <= 60)
    return p[k], a["timestamp"][k].astype(np.float64), r[k]


def all_methods(p, t, ts, T, methods=METHODS):
    W = {m: world(p, t, ts, T, m) for m in methods}
    ok = np.logical_and.reduce([np.isfinite(w[:, 0]) for w in W.values()])
    return {m: w[ok] for m, w in W.items()}, ok


def d0():
    ts = np.arange(0, 1.0001, 0.05); T = np.tile(np.eye(4), (len(ts), 1, 1))
    T[:, :3, :3] = Rotation.from_euler("z", (45 * ts)[:, None], degrees=True).as_matrix(); T[:, 0, 3] = 1.2 * ts
    rng = np.random.default_rng(14); n = 5000
    w = np.c_[np.full(n, 10.0), rng.uniform(-5, 5, n), rng.uniform(-1, 1, n)]; t = rng.uniform(0.4, 0.5, n)
    G = np.linalg.inv(S.interp(ts, T, t) @ S.T_BASE_LIDAR)
    p = np.einsum("nij,nj->ni", G[:, :3, :3], w) + G[:, :3, 3]
    err = np.abs(world(p, t, ts, T, "point") - w).max(); single = np.linalg.norm(world(p, t, ts, T, "single") - w, axis=1)
    return dict(point_max_error_m=float(err), single_max_error_m=float(single.max()), PASS=bool(err < 1e-9))


KNOTS = np.linspace(-15, 375, 7)


def hat(u, knots):
    """Piecewise-linear basis: column j is the hat function centred on knots[j]."""
    B = np.zeros((len(u), len(knots)))
    for j in range(len(knots)):
        lo = knots[j - 1] if j else knots[0] - 1; hi = knots[j + 1] if j < len(knots) - 1 else knots[-1] + 1
        B[:, j] = np.clip(np.minimum((u - lo) / (knots[j] - lo), (hi - u) / (hi - knots[j])), 0, 1)
    return B


def sweep_grid(a, ts, T):
    """One sweep as a 64 x 600 x 2 grid of firing slots with empty slots kept. See the module docstring."""
    p = xyz(a).astype(np.float64); r = np.linalg.norm(p, axis=1); ring = a["ring"].astype(np.int64); t = a["timestamp"].astype(np.float64)
    az = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360; el = np.degrees(np.arcsin(np.clip(p[:, 2] / np.maximum(r, 1e-9), -1, 1)))
    z = np.zeros(64, complex); np.add.at(z, ring, np.exp(2j * np.pi * az / 0.6)); ph = (np.angle(z) / (2 * np.pi) * 0.6) % 0.6
    col = np.round((az - ph[ring]) / 0.6).astype(np.int64) % 600; slot = ring * 600 + col
    o = np.argsort(slot, kind="stable"); first = np.r_[True, slot[o][1:] != slot[o][:-1]]
    rank = np.arange(len(o)) - np.maximum.accumulate(np.where(first, np.arange(len(o)), 0)); echo = np.empty_like(rank); echo[o] = rank
    n = np.bincount(slot, minlength=64 * 600)
    # time model (diag history in the module docstring): the head turns clockwise at a rate that varies within the
    # sweep, each ring has its own time offset, and stamps step once per pair of columns; fitted to the earliest
    # return of each slot as a piecewise-linear curve in azimuth travel plus one offset per ring
    first_t = np.argsort(t)[: max(len(t) // 200, 1)]; a0 = np.degrees(np.angle(np.exp(1j * np.radians(az[first_t])).mean())) % 360
    u = (a0 - az) % 360; tau = t - t.min(); P = np.ptp(t)                       # clockwise travel since the start
    u = np.where((u > 270) & (tau < P / 4), u - 360, np.where((u < 90) & (tau > 3 * P / 4), u + 360, u))   # across the seam
    oe = np.lexsort((t, slot)); e = oe[np.r_[True, slot[oe][1:] != slot[oe][:-1]]]            # earliest return per slot
    has = np.bincount(ring, minlength=64) > 0; held = np.random.default_rng(len(t)).random(len(e)) < 0.5
    def fit(sel):
        X = np.c_[hat(u[e][sel], KNOTS), (ring[e][sel, None] == np.nonzero(has)[0][1:][None, :])]
        return np.linalg.lstsq(X, tau[e][sel], rcond=None)[0]
    def predict(c, uu, rr):
        off = np.zeros(64); off[np.nonzero(has)[0][1:]] = c[len(KNOTS):]; return hat(uu, KNOTS) @ c[:len(KNOTS)] + off[rr]
    c = fit(np.ones(len(e), bool)); ch = fit(~held)
    dt_held = np.abs(tau[e][held] - predict(ch, u[e][held], ring[e][held]))
    saz = (np.arange(600)[None, :] * 0.6 + ph[:, None]) % 360
    us = (a0 - saz) % 360; rr = np.broadcast_to(np.arange(64)[:, None], saz.shape)
    t_start = predict(c, np.zeros(64), np.arange(64)); rate = P / 360            # each ring's sweep starts at its own azimuth
    u0 = -t_start[:, None] / rate; us = (us - u0) % 360 + u0
    st = t.min() + predict(c, us.ravel(), rr.ravel()).reshape(64, 600)          # (64, 600) slot times
    elr = np.array([np.median(el[ring == i]) if (ring == i).any() else np.nan for i in range(64)])
    d = np.stack([np.cos(np.radians(elr))[:, None] * np.cos(np.radians(saz)), np.cos(np.radians(elr))[:, None] * np.sin(np.radians(saz)),
                  np.broadcast_to(np.sin(np.radians(elr))[:, None], saz.shape)], -1)
    G = (S.interp(ts, T, st.ravel()) @ S.T_BASE_LIDAR).reshape(64, 600, 4, 4)
    out = dict(time=st, origin=G[..., :3, 3], direction=np.einsum("rcij,rcj->rci", G[..., :3, :3], d),
               range=np.full((64, 600, 2), np.nan), point=np.full((64, 600, 2, 3), np.nan), count=n.reshape(64, 600))
    keep = echo < 2; w = world(p[keep], t[keep], ts, T, "point")
    out["range"][ring[keep], col[keep], echo[keep]] = r[keep]; out["point"][ring[keep], col[keep], echo[keep]] = w
    f = echo == 0; dd = p[f] / np.maximum(r[f], 1e-9)[:, None]
    ang = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", dd, d[ring[f], col[f]]), -1, 1)))
    out["check"] = dict(returns=len(a), occupied=int((n > 0).sum()), over_two=int((n > 2).sum()),
                        angle_deg=ang[r[f] > 0], dt_s=dt_held)
    return out


def measure_g(i):
    c = sweep_grid(SW[i], TS, TT)["check"]
    return dict(returns=c["returns"], occupied=c["occupied"], over_two=c["over_two"],
                angle=np.histogram(c["angle_deg"], np.linspace(0, 1, 1001))[0], dt=np.histogram(c["dt_s"], np.linspace(0, 1e-3, 1001))[0],
                angle_over=int((c["angle_deg"] >= 1).sum()), dt_over=int((c["dt_s"] >= 1e-3).sum()))


def init():
    global SW, TS, TT
    SW = S.Sweeps("kb04"); TS, TT = S.tum(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")


def measure_a(i):
    p, t, r = returns(SW[i]); W, ok = all_methods(p, t, TS, TT); r = r[ok]
    band = np.clip(np.searchsorted(BANDS, r, "right") - 1, 0, len(BANDS) - 2)
    return {m: np.stack([np.histogram(np.linalg.norm(W[m] - W["point"], axis=1)[band == b], EDGES)[0] for b in range(len(BANDS) - 1)])
            for m in METHODS if m != "point"}


def measure_b(i):
    out = {}
    (p0, t0, r0), (p1, t1, r1) = returns(SW[i]), returns(SW[i + 1])
    W0, ok0 = all_methods(p0, t0, TS, TT); W1, ok1 = all_methods(p1, t1, TS, TT)
    n0, n1 = r0[ok0] <= 20, r1[ok1] <= 20
    for m in METHODS:
        out[m] = float(np.median(cKDTree(W0[m][n0]).query(W1[m][n1])[0]))
    return out


def measure_c(job):
    name, tv, i = job
    z = zipfile.ZipFile(S.seq_dir("kb04") / "processed/vilens-slam/undist-clouds.zip")
    V = xyz(read_pcd(z.read(name))).astype(np.float64); tree = cKDTree(V)
    p, t, r = returns(SW[i]); W, ok = all_methods(p, t, TS, TT)
    Gr = np.linalg.inv(S.interp(TS, TT, [tv])[0])
    if not np.isfinite(Gr).all():
        return None
    return {m: float(np.median(tree.query(W[m] @ Gr[:3, :3].T + Gr[:3, 3])[0])) for m in METHODS}


def survey_map(i):
    p, t, r = returns(SW[i]); W, ok = all_methods(p, t, TS, TT, ("single", "cv", "point", "late50"))
    return {m: w.astype(np.float32) for m, w in W.items()}, r[ok].astype(np.float32)


def pct(h, q):
    c = np.cumsum(h); return float(EDGES[1:][np.searchsorted(c, q * c[-1])]) if c[-1] else float("nan")


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); init()
    cov = np.nonzero(np.isfinite(S.interp(TS, TT, SW.t)[:, 0, 0]) & np.isfinite(S.interp(TS, TT, SW.t + 0.11)[:, 0, 0]))[0]
    z = zipfile.ZipFile(S.seq_dir("kb04") / "processed/vilens-slam/undist-clouds.zip")
    names = sorted(n for n in z.namelist() if n.endswith(".pcd"))
    tv = np.array([int(a) + int(b) * 1e-9 for a, b in (re.search(r"cloud_(\d+)_(\d+)\.pcd", n).groups() for n in names)])
    jobs = [(n, float(x), int(np.searchsorted(SW.t, x) - 1)) for n, x in zip(names, tv)]
    jobs = [j for j in jobs if j[2] in set(cov.tolist())]
    a_idx = cov[len(cov) // 2: len(cov) // 2 + 20] if smoke else cov
    b_idx = np.array([i for i in a_idx if i + 1 in set(cov.tolist())])
    v_idx = a_idx if smoke else cov[::20]
    if smoke:
        jobs = jobs[len(jobs) // 2: len(jobs) // 2 + 10]
    nb = 200 if smoke else 2000
    with RunRecord(out, dict(smoke=smoke, sweeps_a=len(a_idx), pairs_b=len(b_idx), clouds_c=len(jobs), sweeps_v=len(v_idx), resamples=nb),
                   [S.tls_path("kb04"), S.seq_dir("kb04") / "processed/vilens-slam/undist-clouds.zip"]) as rec:
        res = dict(D0=d0())
        with Pool(16, initializer=init) as pool:
            A = pool.map(measure_a, a_idx.tolist(), chunksize=8)
            B = pool.map(measure_b, b_idx.tolist(), chunksize=8)
            C = [c for c in pool.map(measure_c, jobs, chunksize=4) if c is not None]
            Gs = pool.map(measure_g, (np.arange(len(SW)) if not smoke else a_idx).tolist(), chunksize=16)
        ha, hd = np.sum([g["angle"] for g in Gs], 0), np.sum([g["dt"] for g in Gs], 0)
        ca = np.r_[np.cumsum(ha), ha.sum() + sum(g["angle_over"] for g in Gs)]; cd = np.r_[np.cumsum(hd), hd.sum() + sum(g["dt_over"] for g in Gs)]
        def q(c, e, f):                                    # quantile f from a cumulative histogram with an overflow count
            k = np.searchsorted(c, f * c[-1]); return float(e[k + 1]) if k < len(e) - 1 else float("inf")
        ea, ed = np.linspace(0, 1, 1001), np.linspace(0, 1e-3, 1001)
        res["G1"] = dict(sweeps=len(Gs), returns=sum(g["returns"] for g in Gs), occupied=sum(g["occupied"] for g in Gs), over_two=sum(g["over_two"] for g in Gs))
        res["G1"]["PASS"] = bool(smoke or (res["G1"]["returns"] == 396_712_789 and res["G1"]["occupied"] == 198_357_993)) and res["G1"]["over_two"] == 0
        res["G2"] = dict(slots=int(ca[-1]), angle_median_deg=q(ca, ea, 0.5), angle_p99_deg=q(ca, ea, 0.99), dt_median_ms=1e3 * q(cd, ed, 0.5), dt_p99_ms=1e3 * q(cd, ed, 0.99))
        res["G2"]["PASS"] = bool(res["G2"]["angle_p99_deg"] <= 0.1 and res["G2"]["dt_p99_ms"] <= 0.2)
        H = {m: np.sum([x[m] for x in A], 0) for m in A[0]}
        res["A"] = {m: {f"{BANDS[b]}-{BANDS[b + 1]} m": dict(returns=int(h[b].sum()), median_mm=1e3 * pct(h[b], 0.5), p95_mm=1e3 * pct(h[b], 0.95),
                                                         p99_mm=1e3 * pct(h[b], 0.99), max_mm=1e3 * float(EDGES[1:][np.nonzero(h[b])[0].max()]) if h[b].sum() else float("nan"))
                        for b in range(len(BANDS) - 1)} for m, h in H.items()}
        Bm = {m: np.array([x[m] for x in B]) for m in METHODS}; Cm = {m: np.array([x[m] for x in C]) for m in METHODS}
        res["B"] = {m: dict(median_mm=1e3 * float(np.median(v)), mean_mm=1e3 * float(v.mean()), point_better_share=float((Bm["point"] < v).mean())) for m, v in Bm.items()}
        res["B"]["pairs"] = len(B)
        res["C"] = {m: dict(median_mm=1e3 * float(np.median(v)), p90_mm=1e3 * float(np.percentile(v, 90)), point_better_share=float((Cm["point"] < v).mean())) for m, v in Cm.items()}
        res["C"]["clouds"] = len(C)
        res["D2"] = dict(point_median_mm=res["C"]["point"]["median_mm"], point_better_than_single=res["C"]["single"]["point_better_share"])
        res["D2"]["PASS"] = bool(res["D2"]["point_median_mm"] <= 10 and res["D2"]["point_better_than_single"] >= 0.9)
        bB = min(METHODS, key=lambda m: res["B"][m]["median_mm"]); bC = min(METHODS, key=lambda m: res["C"][m]["median_mm"])
        choice = dict(best_B=bB, best_C=bC, chosen=bB if bB == bC else "point")
        out.mkdir(parents=True, exist_ok=True); (out / "decision.json").write_text(json.dumps(choice, indent=1)); res["decision"] = choice
        # validation against the survey, once
        from recon3d.pcd import read_pcd as rp
        G = xyz(rp(S.tls_path("kb04"))); tree = cKDTree(G); del G
        with Pool(16, initializer=init) as pool:
            M = pool.map(survey_map, v_idx.tolist(), chunksize=4)
        r = np.concatenate([x[1] for x in M]).astype(np.float64)
        V = {}; d = {}
        for m in ("single", "cv", "point", "late50"):
            d[m] = tree.query(np.concatenate([x[0][m] for x in M]).astype(np.float64), workers=-1)[0]
        band = np.clip(np.searchsorted(BANDS, r, "right") - 1, 0, len(BANDS) - 2)
        for m, dm in d.items():
            V[m] = dict(returns=len(dm), median_mm=1e3 * float(np.median(dm)), precision=float((dm < TAU).mean()),
                        by_band={f"{BANDS[b]}-{BANDS[b + 1]} m": dict(median_mm=1e3 * float(np.median(dm[band == b])), precision=float((dm[band == b] < TAU).mean()))
                                 for b in range(len(BANDS) - 1) if (band == b).any()})
        k = blocks(np.concatenate([x[0]["point"] for x in M]).astype(np.float64), 10, np.zeros(2))
        ch = choice["chosen"] if choice["chosen"] in d else "point"
        names_v = [ch, "single", "late50"]
        bs = dict(zip(names_v, boot([k] * 3, [d[m] < TAU for m in names_v], nb, np.random.default_rng(14))))
        for ctl, key in (("single", "V1"), ("late50", "V2")):
            diff = V[ch]["precision"] - V[ctl]["precision"]; se = float((bs[ch] - bs[ctl]).std())
            res[key] = dict(method=ch, control=ctl, difference=diff, se=se, z=diff / se, PASS=bool(diff / se > 1.96))
        res["V"] = V
        res["PASS"] = bool(res["D0"]["PASS"] and res["G1"]["PASS"] and res["G2"]["PASS"] and res["D2"]["PASS"] and res["V1"]["PASS"] and res["V2"]["PASS"]); rec.extra["PASS"] = res["PASS"]
        (out / "deskew.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("A", "V")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
