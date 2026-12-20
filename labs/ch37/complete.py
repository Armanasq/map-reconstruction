"""Chapter 37.2: complete a camera's depth image from sparse LiDAR, and score it on held-out returns and on the survey.

    python -W error -m labs.ch37.complete OUT_DIR [--smoke]

Images: every 5 s, from each of the three cameras of Keble College 04. Sparse depth: the returns of the sweeps within
0.05 s of the image (1.5-40 m, identical dual-return copies dropped), each placed with the reference pose at its own
timestamp and moved into the camera at the image time (Chapter 9), as range (distance from the camera centre) at the
projected pixel. Returns on even rings are the input; returns on odd rings are held out, and are never used as input,
also not from other sweeps.
Methods:
 nearest   each pixel takes the range of the nearest input pixel (scipy NearestNDInterpolator)
 linear    barycentric interpolation of range over a Delaunay triangulation of the input pixels (LinearNDInterpolator)
 temporal  nearest, on the input of the sweeps within 1 s of the image (even rings, reference poses)
Every method is evaluated only at pixels inside the convex hull of its input, so that all three answer the same
pixels for the held-out score.
Scores per image: at the held-out returns, the median absolute range error and the share off by more than 10 cm; at
every pixel where the survey gives a range (evaluation only: survey points within 40 m of the camera, projected, the
nearest per pixel after a 3 x 3 minimum), the same two numbers. Paired differences between methods over images, with
a bootstrap over images.

Checks, written before the first run:
 D1 (independent source) at the held-out returns, the survey's rendered range agrees with the LiDAR's: median absolute
    difference at most 5 cm (Chapter 6 measured the survey residual of this LiDAR at -2.0 to +3.2 cm by range)
 D2 (known answer, constructed) a plane 5 m in front of the camera sampled on every other image row: linear
    interpolation reproduces the range of the plane at the skipped rows within 1 mm at the image centre region
    (|u - cx|, |v - cy| < 200 px), where the fisheye's mapping is close to linear over two rows
 D3 (accounting) every held-out return used lies inside its image (asserted per image); input and held-out sets are
    disjoint by construction (ring parity)
Predictions (not checks): linear beats nearest at the held-out returns; temporal beats nearest against the survey.
SMOKE (--smoke): the 12 time points of 100-160 s.
"""
import io, json, os, sys, time, zipfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from labs.ch37.colour import cameras
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord
from recon3d.spires import Sweeps, T_BASE_LIDAR, T_CAM_LIDAR, dual_duplicate_mask, interp, seq_dir, tls_path, tum

KEY = "kb04"; STEP = 5.0; RMAX = 40.0; W = int(os.environ.get("WORKERS", "8")); _G = {}
METHODS = ("nearest", "linear", "temporal")


def returns(S, ts, T, ti, window):
    """World points and ring parity of the returns of the sweeps whose start lies within `window` s of ti."""
    P, odd = [], []
    for j in np.nonzero(np.abs(S.t + 0.05 - ti) <= window)[0]:
        a = S[int(j)]; p = xyz(a).astype(np.float64); r = np.linalg.norm(p, axis=1)
        k = np.isfinite(r) & (r >= 1.5) & (r <= RMAX) & ~dual_duplicate_mask(a)
        G = interp(ts, T, a["timestamp"][k].astype(np.float64)) @ T_BASE_LIDAR; w = np.einsum("nij,nj->ni", G[:, :3, :3], p[k]) + G[:, :3, 3]
        ok = np.isfinite(w[:, 0]); P.append(w[ok]); odd.append((a["ring"][k][ok] % 2) == 1)
    return np.vstack(P), np.concatenate(odd)


def to_pixels(cam, Tc, P):
    Pc = P @ Tc[:3, :3].T + Tc[:3, 3]; front = Pc[:, 2] > 0.2; uv = cam.project(Pc[front]); r = np.linalg.norm(Pc[front], axis=1)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < cam.w) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.h)
    return uv[inside], r[inside], np.nonzero(front)[0][inside]


def tile_index(S, size=10.0):
    k = np.floor(S[:, :2] / size).astype(np.int64); order = np.lexsort((k[:, 1], k[:, 0])); ks = k[order]
    keys, start = np.unique(ks, axis=0, return_index=True); return dict(size=size, order=order, keys=keys, start=np.r_[start, len(order)])


def survey_near(centre):
    """Indices of survey points within RMAX of centre (horizontal tiles first, then the exact distance)."""
    ti = _G["tiles"]; c = (ti["keys"] + 0.5) * ti["size"]; near = np.nonzero(np.linalg.norm(c - centre[:2], axis=1) <= RMAX + ti["size"])[0]
    idx = np.concatenate([ti["order"][ti["start"][j]:ti["start"][j + 1]] for j in near]); S = _G["survey"]
    return idx[np.linalg.norm(S[idx] - centre, axis=1) <= RMAX]


def render_survey(cam, Tc, centre):
    S = _G["survey"]; uv, r, _ = to_pixels(cam, Tc, S[survey_near(centre)])
    u, v = uv[:, 0].astype(int), uv[:, 1].astype(int); img = np.full((cam.h, cam.w), np.inf); np.minimum.at(img, (v, u), r)
    img = ndimage.minimum_filter(img, size=3); img[~np.isfinite(img)] = np.nan; return img


def check_d2():
    cam = cameras()[1]; ys = np.arange(int(cam.cy) - 200, int(cam.cy) + 200); xs = np.arange(int(cam.cx) - 200, int(cam.cx) + 200)
    U, V = np.meshgrid(xs, ys); ray = cam.unproject(np.c_[U.ravel(), V.ravel()]); rng = 5.0 / ray[:, 2]
    even = (V.ravel() % 2) == 0; f = LinearNDInterpolator(np.c_[U.ravel()[even], V.ravel()[even]], rng[even])
    inner = ~even & (np.abs(U.ravel() - cam.cx) < 199) & (np.abs(V.ravel() - cam.cy) < 199)
    err = np.abs(f(np.c_[U.ravel()[inner], V.ravel()[inner]]) - rng[inner]); return dict(pixels=int(inner.sum()), max_m=float(np.nanmax(err)), PASS=bool(np.nanmax(err) <= 1e-3))


def _image(job):
    c, ti = job; cam = _G["cams"][c]; S = _G["S"]; ts, T = _G["ts"], _G["T"]
    Twb = interp(ts, T, [ti])[0]; Tc = T_CAM_LIDAR[c] @ np.linalg.inv(T_BASE_LIDAR) @ np.linalg.inv(Twb)
    P, odd = returns(S, ts, T, ti, 0.05); uv, r, i = to_pixels(cam, Tc, P); odd = odd[i]
    P2, odd2 = returns(S, ts, T, ti, 1.0); uv2, r2, i2 = to_pixels(cam, Tc, P2); odd2 = odd2[i2]
    inp, held = ~odd, odd
    if inp.sum() < 100 or held.sum() < 100:
        return None
    pred = {"nearest": NearestNDInterpolator(uv[inp], r[inp]), "linear": LinearNDInterpolator(uv[inp], r[inp]),
            "temporal": NearestNDInterpolator(uv2[~odd2], r2[~odd2])}
    hull = LinearNDInterpolator(uv[inp], np.ones(int(inp.sum())))
    hq = uv[held]; inh = np.isfinite(hull(hq))
    assert np.all((hq[:, 0] >= 0) & (hq[:, 0] < cam.w) & (hq[:, 1] >= 0) & (hq[:, 1] < cam.h)), "D3: held-out return outside the image"
    out = dict(camera=c, t=ti, input=int(inp.sum()), input_temporal=int((~odd2).sum()), held=int(inh.sum()))
    sv = render_survey(cam, Tc, Twb[:3, 3]); hu = np.minimum(hq[inh].astype(int), [cam.w - 1, cam.h - 1])
    s_at = sv[hu[:, 1], hu[:, 0]]; okd = np.isfinite(s_at)
    out["D1_median_m"] = float(np.median(np.abs(s_at[okd] - r[held][inh][okd]))) if okd.sum() else None
    gv, gu = np.mgrid[0:cam.h:4, 0:cam.w:4]; g = np.c_[gu.ravel(), gv.ravel()]; gin = np.isfinite(hull(g)) & np.isfinite(sv[gv.ravel(), gu.ravel()])
    for m, f in pred.items():
        e = np.abs(f(hq[inh]) - r[held][inh]); es = np.abs(f(g[gin]) - sv[gv.ravel()[gin], gu.ravel()[gin]])
        out[m] = dict(held_median_m=float(np.median(e)), held_over_10cm=float((e > 0.1).mean()),
                      survey_median_m=float(np.median(es)), survey_over_10cm=float((es > 0.1).mean()), survey_pixels=int(gin.sum()))
    return out


def _reopen():
    _G["S"] = Sweeps(KEY)


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True); seq = seq_dir(KEY)
    tj = seq / "processed/trajectory/gt-tum.txt"; ts, T = tum(tj)
    with RunRecord(out, dict(smoke=smoke, step_s=STEP, rmax=RMAX, methods=METHODS), [seq / "raw/lidar-clouds.zip", tj, tls_path(KEY)]):
        t0w = time.time(); res = dict(D2=check_d2()); print("D2", res["D2"], flush=True)
        a = read_pcd(tls_path(KEY)); _G.update(survey=xyz(a).astype(np.float64)); _G["tiles"] = tile_index(_G["survey"])
        _G.update(cams=cameras(), S=Sweeps(KEY), ts=ts, T=T)
        times = np.arange(ts[0] + 100, ts[0] + 160, STEP) if smoke else np.arange(ts[0] + 5, ts[-1] - 5, STEP)
        jobs = [(c, float(t)) for t in times for c in range(3)]
        with ProcessPoolExecutor(W, mp_context=get_context("fork"), initializer=_reopen) as pool:
            rows = [r for r in pool.map(_image, jobs) if r is not None]
        res["images"] = len(rows); res["skipped"] = len(jobs) - len(rows)
        d1 = np.array([r["D1_median_m"] for r in rows if r["D1_median_m"] is not None])
        res["D1"] = dict(images=len(d1), median_of_image_medians_m=float(np.median(d1)), PASS=bool(np.median(d1) <= 0.05))
        res["D3"] = dict(PASS=True, note="asserted per image")
        rng = np.random.default_rng(372); res["methods"] = {}
        for m in METHODS:
            res["methods"][m] = {k: float(np.median([r[m][k] for r in rows])) for k in ("held_median_m", "held_over_10cm", "survey_median_m", "survey_over_10cm")}
        def paired(a, b, key):
            d = np.array([r[a][key] - r[b][key] for r in rows]); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
            return dict(mean=float(d.mean()), se=float(np.std(bs)))
        res["linear_minus_nearest_held"] = paired("linear", "nearest", "held_median_m")
        res["temporal_minus_nearest_survey"] = paired("temporal", "nearest", "survey_median_m")
        res["rows"] = rows; res["PASS"] = bool(res["D1"]["PASS"] and res["D2"]["PASS"]); res["seconds"] = time.time() - t0w
        print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1), flush=True)
        (out / "complete.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
