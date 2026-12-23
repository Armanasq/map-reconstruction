"""What the rendered survey of complete.py measures, how much of an image one sweep covers, and input against method (Sections 37.2 and 37.5).

    python -W error -m labs.ch37.diag_render OUT_DIR [--smoke]

render_survey keeps the nearest survey point in each pixel and then the smallest range of 3 x 3 pixels, so it should lie in front of the surface.
An outside check of 20 images had found it 2.3 cm in front of the survey's own planes. Here a held-out return is compared with
 rendered   complete.py's image at its pixel
 plane      the plane through the survey points within 10 cm of the return (at least 10, 90 % of them within 2 cm of it), met by the return's own ray
Every 20th of the 405 images. The survey is used for evaluation only.
Rules, written before the first run:
 bookkeeping: the median distance to the rendered survey is complete.json's D1, image by image, to 1e-6 m (its row's own seeds of rounding).
 known answer: on made-up ground 1.5 m below camera 1, sampled every 1 cm, the plane gives each range to 1e-6 m, and the rendered image is nearer
 than the ground at the median.
 H_render: the filter biases the survey towards the camera if, over the images, rendered minus plane is below zero by more than 3 standard errors.
Counts without a rule: pixels of each of the 405 images that hold a return of its sweep; images in which planes through one sweep
(diag_planes) have a lower median than the nearest of 1 s of sweeps (complete); rings in one sweep.
SMOKE (--smoke): 3 images.
"""
import json, os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

from labs.ch37 import complete as C
from labs.ch37.diag_surface import survey_blocks
from recon3d.runrec import RunRecord
from recon3d.spires import T_BASE_LIDAR, T_CAM_LIDAR, interp, seq_dir, tls_path, tum

ROOT = Path(__file__).resolve().parents[2]


def rendered(cam, Tc, near, centre):
    """complete.render_survey on the points `near`, two million at a time."""
    img = np.full((cam.h, cam.w), np.inf)
    for a in range(0, len(near), 2_000_000):
        q = near[a:a + 2_000_000].astype(np.float64); q = q[np.linalg.norm(q - centre, axis=1) <= C.RMAX]; uv, r, _ = C.to_pixels(cam, Tc, q); np.minimum.at(img, (uv[:, 1].astype(int), uv[:, 0].astype(int)), r)
    img = ndimage.minimum_filter(img, size=3); img[~np.isfinite(img)] = np.nan; return img


def to_plane(survey, W, origin):
    """Range from origin along the ray to each world point W at which the survey's local plane is met; NaN where there is none."""
    out = np.full(len(W), np.nan); tree = cKDTree(survey, balanced_tree=False, compact_nodes=False)
    for i, nb in enumerate(tree.query_ball_point(W, 0.10)):
        if len(nb) < 10:
            continue
        q = survey[nb]; m = q.mean(0); n = np.linalg.svd(q - m, full_matrices=False)[2][2]; ray = (W[i] - origin) / np.linalg.norm(W[i] - origin); c = n @ ray
        if (np.abs((q - m) @ n) <= 0.02).mean() >= 0.9 and abs(c) > 0.05:
            out[i] = n @ (m - origin) / c
    return out


def known():
    cam = C.cameras()[1]; g = np.arange(-3, 3, 0.01); x, z = np.meshgrid(g, np.arange(3, 14, 0.01)); G = np.c_[x.ravel(), np.full(x.size, 1.5), z.ravel()]; rng = np.random.default_rng(37)
    W = np.c_[rng.uniform(-2, 2, 2000), np.full(2000, 1.5), rng.uniform(4, 12, 2000)]; r = np.linalg.norm(W, axis=1); im = rendered(cam, np.eye(4), G, np.zeros(3))
    uv = cam.project(W).astype(int); f = im[uv[:, 1], uv[:, 0]] - r; p = to_plane(G, W, np.zeros(3)) - r; res = dict(rendered_minus_truth_m=float(np.nanmedian(f)), plane_worst_m=float(np.abs(p).max()))
    res["PASS"] = bool(res["plane_worst_m"] <= 1e-6 and res["rendered_minus_truth_m"] < 0); return res


def main(out, smoke):
    t = time.time(); tj = seq_dir(C.KEY) / "processed/trajectory/gt-tum.txt"; ts, T = tum(tj); S = C.Sweeps(C.KEY); cams = C.cameras(); ref = json.loads((ROOT / "results/ch37/complete/full/complete.json").read_text())["rows"]
    res = dict(known=known(), rings=int(len(np.unique(S[1000]["ring"])))); print(res, flush=True); P, B = survey_blocks(); rows = []; rng = np.random.default_rng(3703); print("survey", round(time.time() - t), "s", flush=True)
    for q in ref[::20][:3] if smoke else ref[::20]:
        c, ti = q["camera"], q["t"]; Twb = interp(ts, T, [ti])[0]; Tc = T_CAM_LIDAR[c] @ np.linalg.inv(T_BASE_LIDAR) @ np.linalg.inv(Twb); W, odd = C.returns(S, ts, T, ti, 0.05); uv, r, i = C.to_pixels(cams[c], Tc, W); odd = odd[i]; W = W[i]
        h = odd.copy(); h[odd] = np.isfinite(LinearNDInterpolator(uv[~odd], np.ones(int((~odd).sum())))(uv[odd])); W, uv, r = W[h], uv[h], r[h]; centre = Twb[:3, 3]
        near = np.concatenate([P[s] for s in B.near(centre, C.RMAX)]); im = rendered(cams[c], Tc, near, centre); u = np.minimum(uv.astype(int), [cams[c].w - 1, cams[c].h - 1]); f = im[u[:, 1], u[:, 0]]; del im
        ok = np.isfinite(f); d1 = float(np.median(np.abs(f[ok] - r[ok]))); s = rng.choice(len(W), min(1500, len(W)), replace=False); tree = cKDTree(W[s]); close = np.concatenate([np.isfinite(tree.query(near[a:a + 2_000_000], distance_upper_bound=0.1)[0]) for a in range(0, len(near), 2_000_000)]); near = near[close].astype(np.float64); p = to_plane(near, W[s], np.linalg.inv(Tc)[:3, 3]); k = np.isfinite(p) & np.isfinite(f[s]); a, b, l = f[s][k], p[k], r[s][k]
        rows.append(dict(camera=c, t=ti, returns=int(k.sum()), D1_off=abs(d1 - q["D1_median_m"]), rendered_minus_plane=float(np.median(a - b)), rendered_minus_lidar=float(np.median(a - l)), lidar_minus_plane=float(np.median(l - b)), abs_rendered_lidar=float(np.median(np.abs(a - l))), abs_lidar_plane=float(np.median(np.abs(l - b)))))
        print(rows[-1], round(time.time() - t), "s", flush=True)
    mean = lambda k: [float(np.mean([v[k] for v in rows])), float(np.std([v[k] for v in rows], ddof=1) / np.sqrt(len(rows)))]
    res.update(images=len(rows), bookkeeping=dict(worst_m=max(v["D1_off"] for v in rows)), **{k: dict(mean=mean(k), median=float(np.median([v[k] for v in rows]))) for k in rows[0] if k not in ("camera", "t", "returns", "D1_off")})
    res["bookkeeping"]["PASS"] = res["bookkeeping"]["worst_m"] <= 1e-6; m, e = res["rendered_minus_plane"]["mean"]; res["H_render"] = bool(m < -3 * e); share = []
    for q in ref[:6] if smoke else ref:
        Tc = T_CAM_LIDAR[q["camera"]] @ np.linalg.inv(T_BASE_LIDAR) @ np.linalg.inv(interp(ts, T, [q["t"]])[0]); uv = C.to_pixels(cams[q["camera"]], Tc, C.returns(S, ts, T, q["t"], 0.05)[0])[0].astype(int); share.append(100 * len(np.unique(uv[:, 1] * cams[q["camera"]].w + uv[:, 0])) / (cams[q["camera"]].w * cams[q["camera"]].h))
    pl = json.loads((ROOT / "results/ch37/diag_planes/full.json").read_text())["rows"]; res["pixels_with_a_return_pct"] = dict(images=len(share), median=float(np.median(share)), p5=float(np.percentile(share, 5)), p95=float(np.percentile(share, 95)))
    dm = lambda k: [float(x) for x in (lambda v: (v.mean(), v.std(ddof=1) / np.sqrt(len(v))))(np.array([a["planes"][k] - b["temporal"][k] for a, b in zip(pl, ref)]))]
    res["planes_against_temporal"] = dict(images_lower_median=int(sum(a["planes"]["held_median_m"] < b["temporal"]["held_median_m"] for a, b in zip(pl, ref))), median=dm("held_median_m"), over_10cm=dm("held_over_10cm")); res["seconds"] = time.time() - t
    print(json.dumps(res, indent=1), flush=True); return dict(res, rows=rows)


if __name__ == "__main__":
    out = Path(sys.argv[1]) / ("smoke" if "--smoke" in sys.argv else "full"); out.mkdir(parents=True, exist_ok=True)
    with RunRecord(out, dict(smoke="--smoke" in sys.argv), [seq_dir(C.KEY) / "raw/lidar-clouds.zip", tls_path(C.KEY)]):
        (out / "diag_render.json").write_text(json.dumps(main(out, "--smoke" in sys.argv), indent=1))
