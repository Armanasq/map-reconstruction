"""Chapter 37.1: colour a LiDAR map from the three fisheye cameras, with and without an occlusion test.

    python -W error -m labs.ch37.colour OUT_DIR [--smoke] [--closed]

Map: every 10th sweep of Keble College 04 (returns 1.5-40 m, identical dual-return copies dropped), each return
placed with the reference pose at its own timestamp, thinned to one point per 5 cm voxel. The reference is used so
that the colouring is judged apart from trajectory error (Chapters 28-31 measure that).
Views: one image per second from each camera (Chapter 9's projection: T_cam_lidar of the published calibration and
the reference pose at the image time). A map point gets a view from an image if it lies in front of the camera, within
30 m, and projects inside the image. With the occlusion test it must also be no deeper than the nearest map point in
its 4 x 4 pixel cell plus max(0.10 m, 2 % of its depth): a z-buffer built from the map itself. Without the test every
projecting point takes the pixel's colour. Each point keeps up to 6 views in time order; its colour is the per-channel
median of its views.
Measures, for both settings: (a) agreement between two views of the same point at least 2 s apart (mean absolute
difference over R, G, B, 0-255); (b) agreement with the survey's own colour (evaluation only): each coloured point's
nearest survey point within 3 cm, after one per-channel gain and offset fitted between the two on the occlusion-tested
points and applied to both settings; median and 90th percentile of the absolute residual, paired over points coloured
in both settings, with a bootstrap over 10 m blocks.

Checks, written before the first run:
 C1 (independent implementation) recon3d.camera.Fisheye.project against pycolmap's OPENCV_FISHEYE camera model on
    20,000 rays up to 95 deg from the axis, for each camera: largest difference at most 1e-6 px
 C2 (known answer, hand calculation) a wall at 10 m (8 x 8 m, 2 cm grid) behind a 1 x 1 m square at 5 m, seen along
    the axis: a wall point is hidden iff |x| <= 1 m and |y| <= 1 m. Without the test every hidden point is visible;
    with it at most 1 % of the hidden points are visible and at least 99 % of the others are
 C3 (independent reader) the survey's first 1,000 records unpacked by hand with struct (24 bytes: intensity, rgb,
    x, y, z, 4 pad bytes; rgb a float32 holding 0x00RRGGBB) equal the course reader's values; and the file size is the
    header plus 64,603,395 x 24 bytes
 C4 (accounting) every stored view lies inside its image and in front of its camera
Note on C1, 22 Dec 2026: rays are drawn up to 95 deg from the axis, but only those in front of the camera (z > 0, below 90 deg) are
compared; `rays` in the record counts them. The model beyond 90 deg is not tested by it.
Predictions (not checks): the occlusion test lowers the 90th percentile of both measures; the median changes by less.
Answerability: block bootstrap standard errors of the paired difference are measured on the smoke run and reported
before the full run; an effect is claimed only beyond 3 of them.
SMOKE (--smoke): 60 s (100-160 s after the start of the reference).

Added on 22 December 2026: --closed. C2 samples its square every 2 cm, the map holds a point every 5 cm, and at that
spacing the 4 x 4 pixel cells between the points of a near surface stay empty: what is behind shows through (diag_cell.py).
The option replaces the cells by a depth image closed over the gap between map points (function `closed_image`), and C2
is then run at both spacings with its criterion unchanged. Without the option everything is as in the published runs.
"""
import io, json, os, struct, sys, time, zipfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.spatial import cKDTree

from labs.ch28 import odom as O
from recon3d.camera import Fisheye
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord
from recon3d.spires import ROOT, Sweeps, T_BASE_LIDAR, T_CAM_LIDAR, dual_duplicate_mask, interp, seq_dir, tls_path, tum

FINE = 2                    # --closed: the depth image has FINE x FINE pixels per image pixel (reason: closed_image)
SECOND = float(np.sqrt(2.75 / 3))      # --closed: second radius of the closing over the first (same place)
KEY = "kb04"; VOX = 0.05; RMAX = 40.0; DMAX = 30.0; CELL = 4; TOL, TOL_REL = 0.10, 0.02; K = 6; EVERY = 10
W = int(os.environ.get("WORKERS", "8")); _G = {}


def cameras():
    return [Fisheye.from_yaml(ROOT / f"calibration/cam{c}.yaml") for c in range(3)]


def _jit():
    """The two loops over discs of pixels, compiled on first use (numba is needed for --closed only)."""
    if "jit" in _G:
        return _G["jit"]
    from numba import njit

    @njit(nogil=True)
    def dilate(u, v, d, R, w, h):
        """Each point covers the disc of radius R around its pixel at its own range. Returns, for every pixel, the smallest
        range covering it (inf: none) and the radius of the disc that gave it."""
        f4 = np.float32; z = np.full((h, w), f4(np.inf)); rad = np.zeros((h, w), f4); z0 = np.full((h, w), f4(np.inf)); r0 = np.zeros((h, w), f4)
        for i in range(len(u)):                                 # of several points in one pixel the nearest covers most
            if d[i] < z0[v[i], u[i]]:
                z0[v[i], u[i]] = d[i]; r0[v[i], u[i]] = R[i]
        for y in range(h):
            for x in range(w):
                if z0[y, x] == np.inf:
                    continue
                a, r = z0[y, x], r0[y, x]; m = int(r)
                for yy in range(max(0, y - m), min(h, y + m + 1)):
                    c = int(np.sqrt(r * r - (yy - y) ** 2))
                    for xx in range(max(0, x - c), min(w, x + c + 1)):
                        if a < z[yy, xx]:
                            z[yy, xx] = a; rad[yy, xx] = r
        return z, rad

    @njit(nogil=True)
    def covered(z, rad, u, v, lim):
        """True where every pixel of the disc around (u, v) is covered by something nearer than lim (the erosion that
        completes the closing; it stops at the first pixel that is not)."""
        h, w = z.shape; out = np.zeros(len(u), np.bool_)
        for i in range(len(u)):
            x, y = u[i], v[i]
            if not z[y, x] < lim[i]:
                continue
            r = rad[y, x]; m = int(r); hid = True
            for yy in range(max(0, y - m), min(h, y + m + 1)):
                c = int(np.sqrt(r * r - (yy - y) ** 2))
                for xx in range(max(0, x - c), min(w, x + c + 1)):
                    if not z[yy, xx] < lim[i]:
                        hid = False; break
                if not hid:
                    break
            out[i] = hid
        return out

    _G["jit"] = dilate, covered; return _G["jit"]


def pixel_radius(cam, Pc, vox):
    """Radius in pixels of a map point's disc. A map with one point per voxel of side `vox` has, for every place on a
    surface, a point in that place's own voxel, so at most sqrt(3) vox away; seen from range r that is an angle of at
    most asin(sqrt(3) vox / r). The fisheye turns it into pixels with its larger local scale (across or along the radius);
    sqrt(2) px cover the rounding of the two pixels compared. In pixels of the depth image, FINE to one image pixel."""
    r = np.linalg.norm(Pc, axis=1); t = np.arctan2(np.hypot(Pc[:, 0], Pc[:, 1]), Pc[:, 2]); t = np.maximum(t, 1e-6)
    t2 = t * t; k1, k2, k3, k4 = cam.k; along = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
    return FINE * max(cam.fx, cam.fy) * np.maximum(cam.theta_d(t) / np.sin(t), along) * np.arcsin(np.minimum(1.0, np.sqrt(3) * vox / r)) + np.sqrt(2)


def fine_pixels(uv):
    return np.rint((uv + 0.5) * FINE - 0.5).astype(np.int64)


def closed_image(cam, px, d, R):
    """Depth image of points at the fine pixels px and ranges d, each drawn as a disc of its radius R, and the radius
    that `hidden` then looks around each pixel. The two steps are a morphological closing: gaps between map points are
    filled, and the outline of a surface does not grow. The second radius is a little smaller than the first: between two
    samples one voxel apart on a straight edge, discs of rho = sqrt(3) vox cover rho - sqrt(rho^2 - vox^2 / 4) less than
    at the samples, so the second radius is sqrt(2.75) vox. Two pixels per image pixel, because at 30 m, the largest range
    used, one image pixel spans 0.86 m of the ground seen from 1.5 m above it, more than the tolerance of 0.6 m."""
    z, rad = _jit()[0](px[:, 0], px[:, 1], d, R, FINE * cam.w, FINE * cam.h)
    return z, np.float32(np.sqrt(2)) + np.maximum(rad - np.float32(np.sqrt(2)), 0) * np.float32(SECOND)


def hidden(image, px, lim):
    """True for the points at fine pixels px whose surroundings are covered, without a gap, by something nearer than lim."""
    return _jit()[1](*image, px[:, 0], px[:, 1], lim)


def visible(cam, Pc, occlusion, vox=None):
    """Indices of camera-frame points that take a colour from this view, and their pixels. vox: the map's voxel size,
    for the depth image closed over that spacing; None: the 4 x 4 pixel cells of the published runs."""
    d = np.linalg.norm(Pc, axis=1); ok = np.nonzero((Pc[:, 2] > 0.2) & (d <= DMAX))[0]
    uv = cam.project(Pc[ok]); inside = (uv[:, 0] >= 0) & (uv[:, 0] < cam.w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.h - 1)
    ok, uv, d = ok[inside], uv[inside], d[ok][inside]
    if occlusion and len(ok) and vox is not None:
        px = fine_pixels(uv); image = closed_image(cam, px, d, pixel_radius(cam, Pc[ok], vox))
        keep = ~hidden(image, px, d - np.maximum(TOL, TOL_REL * d)); ok, uv = ok[keep], uv[keep]
    elif occlusion and len(ok):
        cu, cv = (uv[:, 0] // CELL).astype(np.int64), (uv[:, 1] // CELL).astype(np.int64); nc = (cam.w + CELL - 1) // CELL
        cell = cv * nc + cu; zb = np.full(cell.max() + 1, np.inf); np.minimum.at(zb, cell, d)
        keep = d <= zb[cell] + np.maximum(TOL, TOL_REL * d); ok, uv = ok[keep], uv[keep]
    return ok, uv


def check_c1():
    import pycolmap
    out = {}; rng = np.random.default_rng(37)
    for c, cam in enumerate(cameras()):
        th = np.radians(rng.uniform(0, 95, 20000)); ph = rng.uniform(0, 2 * np.pi, 20000)
        P = np.c_[np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)] * rng.uniform(1, 30, 20000)[:, None]
        pc = pycolmap.Camera(model="OPENCV_FISHEYE", width=cam.w, height=cam.h, params=[cam.fx, cam.fy, cam.cx, cam.cy, *cam.k])
        ok = P[:, 2] > 0; ref = np.array(pc.img_from_cam(P[ok]))
        err = float(np.abs(cam.project(P[ok]) - ref).max()); out[f"cam{c}"] = dict(rays=int(ok.sum()), max_px=err, PASS=bool(err <= 1e-6))
    out["PASS"] = all(v["PASS"] for v in out.values()); return out


def check_c2(step=0.02, vox=None):
    cam = cameras()[1]; g = np.arange(-4, 4 + 1e-9, 0.02); X, Y = np.meshgrid(g, g); wall = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 10.0)]
    b = np.arange(-0.5, 0.5 + 1e-9, step); BX, BY = np.meshgrid(b, b); box = np.c_[BX.ravel(), BY.ravel(), np.full(BX.size, 5.0)]
    P = np.vstack([wall, box]); hidden = (np.abs(wall[:, 0]) <= 1.0) & (np.abs(wall[:, 1]) <= 1.0); nw = len(wall)
    res = {}
    for occ in (False, True):
        idx, _ = visible(cam, P, occ, vox); vis = np.zeros(len(P), bool); vis[idx] = True; seen = vis[:nw]
        inview = np.zeros(nw, bool); i0, _ = visible(cam, wall, False); inview[i0] = True
        res["with_test" if occ else "without_test"] = dict(hidden=int((hidden & inview).sum()), hidden_visible=int((seen & hidden & inview).sum()),
                                                         open=int((~hidden & inview).sum()), open_visible=int((seen & ~hidden & inview).sum()))
    a, b_ = res["without_test"], res["with_test"]
    res["PASS"] = bool(a["hidden_visible"] == a["hidden"] and b_["hidden_visible"] <= 0.01 * b_["hidden"] and b_["open_visible"] >= 0.99 * b_["open"])
    return res


def survey_colour():
    p = tls_path(KEY); a = read_pcd(p)
    with open(p, "rb") as fh:
        head = b""
        while not head.endswith(b"DATA binary\n"):
            head += fh.read(1)
        raw = fh.read(24 * 1000); n_hdr = len(head)
    man = np.array([struct.unpack("<5f4B", raw[24 * i:24 * i + 24])[:5] for i in range(1000)])
    rgb = a["rgb"][:1000].view(np.uint32); mrgb = np.frombuffer(np.float32(man[:, 1]).tobytes(), np.uint32)
    size_ok = os.path.getsize(p) == n_hdr + len(a) * 24
    c3 = dict(header_bytes=n_hdr, points=len(a), size_ok=bool(size_ok),
              same_xyz=bool(np.array_equal(np.c_[a["x"][:1000], a["y"][:1000], a["z"][:1000]].astype(np.float64), man[:, 2:5])),
              same_rgb=bool(np.array_equal(rgb, mrgb)))
    c3["PASS"] = bool(size_ok and c3["same_xyz"] and c3["same_rgb"])
    u = a["rgb"].view(np.uint32); col = np.c_[(u >> 16) & 255, (u >> 8) & 255, u & 255].astype(np.uint8)
    return xyz(a).astype(np.float64), col, c3


def build_map(S, ts, T, t0, t1):
    pts = []
    for j in np.nonzero((S.t >= t0) & (S.t < t1))[0][::EVERY]:
        a = S[int(j)]; p = xyz(a).astype(np.float64); r = np.linalg.norm(p, axis=1)
        k = np.isfinite(r) & (r >= 1.5) & (r <= RMAX) & ~dual_duplicate_mask(a)
        G = interp(ts, T, a["timestamp"][k].astype(np.float64)) @ T_BASE_LIDAR; w = np.einsum("nij,nj->ni", G[:, :3, :3], p[k]) + G[:, :3, 3]
        pts.append(w[np.isfinite(w[:, 0])])
    return O.voxel_down(np.vstack(pts), VOX)


def _view(job):
    from PIL import Image
    c, name, ti = job; cam = _G["cams"][c]; Tc = T_CAM_LIDAR[c] @ np.linalg.inv(T_BASE_LIDAR) @ np.linalg.inv(interp(_G["ts"], _G["T"], [ti])[0])
    M = _G["M"]; Pc = M @ Tc[:3, :3].T + Tc[:3, 3]
    im = np.asarray(Image.open(io.BytesIO(_G["zip"].read(name))).convert("RGB"))
    out = {}
    for occ in (False, True):
        idx, uv = visible(cam, Pc, occ, _G.get("vox")); u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        assert np.all((u >= 0) & (u < cam.w) & (v >= 0) & (v < cam.h)) and np.all(Pc[idx, 2] > 0), "C4"
        out[occ] = (idx.astype(np.int64), im[v, u])
    return ti, out


def _reopen():
    _G["zip"] = zipfile.ZipFile(seq_dir(KEY) / "raw/images.zip")


def blocks(P, size=10.0):
    k = np.floor(P[:, :2] / size).astype(np.int64); _, inv = np.unique(k, axis=0, return_inverse=True); return inv.ravel()


def boot_diff(a, b, blk, rng, q, nb=200):
    """Paired difference of the q-th percentile (a - b), bootstrap over blocks: (estimate, se)."""
    nbk = blk.max() + 1; order = np.argsort(blk, kind="stable"); starts = np.searchsorted(blk[order], np.arange(nbk))
    ends = np.r_[starts[1:], len(blk)]; est = np.percentile(a, q) - np.percentile(b, q); bs = []
    for _ in range(nb):
        pick = rng.integers(0, nbk, nbk); sel = np.concatenate([order[starts[i]:ends[i]] for i in pick])
        bs.append(np.percentile(a[sel], q) - np.percentile(b[sel], q))
    return float(est), float(np.std(bs))


def main(out, smoke, closed=False):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True); seq = seq_dir(KEY)
    tj = seq / "processed/trajectory/gt-tum.txt"; ts, T = tum(tj)
    cfg = dict(smoke=smoke, vox=VOX, rmax=RMAX, dmax=DMAX, cell=CELL, tol=[TOL, TOL_REL], views=K, every=EVERY, image_rate_hz=1, **(dict(occlusion="closed over the voxel size") if closed else {}))
    with RunRecord(out, cfg, [seq / "raw/images.zip", seq / "raw/lidar-clouds.zip", tj, tls_path(KEY)] + [ROOT / f"calibration/cam{c}.yaml" for c in range(3)]):
        res = dict(C1=check_c1()); print("C1", res["C1"], flush=True)
        if closed:
            c2 = {f"square every {int(100 * s)} cm": check_c2(s, VOX) for s in (0.02, VOX)}; res["C2"] = dict(c2, PASS=all(v["PASS"] for v in c2.values()))
        else:
            res["C2"] = check_c2()
        print("C2", res["C2"], flush=True)
        survey, scol, res["C3"] = survey_colour(); print("C3", res["C3"], flush=True)
        t0w = time.time(); t0, t1 = (ts[0] + 100, ts[0] + 160) if smoke else (ts[0] + 1, ts[-1] - 1)
        S = Sweeps(KEY); M = build_map(S, ts, T, t0, t1); res["map_points"] = len(M); print("map", len(M), round(time.time() - t0w), "s", flush=True)
        z = zipfile.ZipFile(seq / "raw/images.zip"); jobs = []
        for c in range(3):
            nm = sorted(n for n in z.namelist() if n.startswith(f"cam{c}/") and n.endswith(".jpg")); ti = np.array([float(Path(n).stem) for n in nm])
            for s in np.arange(np.ceil(t0), t1, 1.0):
                i = int(np.argmin(np.abs(ti - s)))
                if abs(ti[i] - s) < 0.05:
                    jobs.append((c, nm[i], float(ti[i])))
        jobs.sort(key=lambda j: j[2]); res["images"] = len(jobs)
        _G.update(cams=cameras(), ts=ts, T=T, M=M, vox=VOX if closed else None)
        slots = {o: (np.zeros((len(M), K, 3), np.uint8), np.full((len(M), K), np.nan), np.zeros(len(M), np.int64)) for o in (False, True)}
        views = {False: 0, True: 0}
        with ProcessPoolExecutor(W, mp_context=get_context("fork"), initializer=_reopen) as pool:
            for ti, o_ in pool.map(_view, jobs, chunksize=4):
                for occ, (idx, col) in o_.items():
                    C, Tm, n = slots[occ]; views[occ] += len(idx); f = n[idx] < K; i_ = idx[f]
                    C[i_, n[i_]] = col[f]; Tm[i_, n[i_]] = ti; n[i_] += 1
        res["C4"] = dict(views_with_test=views[True], views_without=views[False], PASS=True); print("views", views, round(time.time() - t0w), "s", flush=True)
        rng = np.random.default_rng(370); blk = blocks(M); res["settings"] = {}; final = {}
        for occ in (False, True):
            C, Tm, n = slots[occ]; got = n > 0; m = np.minimum(n, K)
            med = np.zeros((len(M), 3));
            for kk in range(1, K + 1):
                s_ = m == kk
                if s_.any():
                    med[s_] = np.median(C[s_, :kk].astype(np.float64), axis=1)
            final[occ] = (got, med)
            dt_ = np.abs(Tm - Tm[:, :1]); far = np.argmax(np.where(np.isfinite(dt_), dt_, -1.0), axis=1)
            two = (m >= 2) & (np.abs(Tm[np.arange(len(M)), far] - Tm[:, 0]) >= 2.0)
            dv = np.abs(C[two, 0].astype(float) - C[np.nonzero(two)[0], far[two]].astype(float)).mean(1)
            res["settings"]["with_test" if occ else "without_test"] = dict(coloured=int(got.sum()), views_mean=float(m[got].mean()),
                                                                          pairs=int(two.sum()), view_diff_median=float(np.median(dv)), view_diff_p90=float(np.percentile(dv, 90)),
                                                                          pair_dt_median_s=float(np.median(np.abs(Tm[np.nonzero(two)[0], far[two]] - Tm[two, 0]))))
            final[occ] += (two, dv)
            print("occlusion" if occ else "none", res["settings"]["with_test" if occ else "without_test"], flush=True)
        both2 = final[True][2] & final[False][2]
        dv_on = np.zeros(len(M)); dv_off = np.zeros(len(M)); dv_on[final[True][2]] = final[True][3]; dv_off[final[False][2]] = final[False][3]
        res["paired_view_diff"] = dict(points=int(both2.sum()), **{f"p{q}": boot_diff(dv_on[both2], dv_off[both2], blk[both2], rng, q) for q in (50, 90)})
        print("paired view diff", res["paired_view_diff"], flush=True)
        both = final[True][0] & final[False][0]; d, j = cKDTree(survey).query(M[both], distance_upper_bound=0.03, workers=-1); near = np.isfinite(d)
        idx = np.nonzero(both)[0][near]; sc = scol[j[near]].astype(float)
        gain = [np.polyfit(final[True][1][idx, ch], sc[:, ch], 1) for ch in range(3)]
        resid = {o: np.abs(np.stack([np.polyval(gain[ch], final[o][1][idx, ch]) for ch in range(3)], 1) - sc).mean(1) for o in (False, True)}
        res["survey"] = dict(points=int(len(idx)), gain_offset=[g.tolist() for g in gain],
                             with_test=dict(median=float(np.median(resid[True])), p90=float(np.percentile(resid[True], 90))),
                             without_test=dict(median=float(np.median(resid[False])), p90=float(np.percentile(resid[False], 90))),
                             **{f"paired_p{q}": boot_diff(resid[True], resid[False], blk[idx], rng, q) for q in (50, 90)})
        print("survey", res["survey"], flush=True)
        np.savez_compressed(out / "coloured.npz", M=M[final[True][0]].astype(np.float32), rgb=final[True][1][final[True][0]].astype(np.uint8))
        res["PASS"] = all(res[k]["PASS"] for k in ("C1", "C2", "C3", "C4")); res["seconds"] = time.time() - t0w
        (out / "colour.json").write_text(json.dumps(res, indent=1)); print("PASS", res["PASS"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv, "--closed" in sys.argv)
