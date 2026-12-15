"""Chapter 7 lab: undistort the fisheye images of Keble College 04 and check their calibration against straight edges.

    python -m labs.ch07.lines OUT_DIR [--smoke]

Calibration: calibration/cam{0,1,2}.yaml of the dataset (Kalibr, equidistant model). A second, independent estimate
of the same intrinsics comes from COLMAP's self-calibration of the sequence (processed/colmap/transforms_colmap.json,
OPENCV_FISHEYE, one set per camera). N images per camera, spread evenly over the sequence, from raw/images.zip.

Edges: Canny (sigma 2, thresholds at the 80th and 90th percentile of the gradient), junction pixels removed, chains of
at least 80 pixels kept if they span at least 150 px once undistorted. A straight line in space projects to a great
circle of the sphere of rays, so a chain's straightness is the RMS angular distance of its rays from their best-fit
great circle, times f (pixels near the image centre).

Check, written before running:
 C2 (two calibrations) Kalibr's and COLMAP's intrinsics map the same rays to pixels within 3 px at the 95th
    percentile over a 20 px grid of the image, on each camera.
Reported: chain straightness in the raw image and undistorted with Kalibr and with COLMAP; the 25th percentile of chain
straightness while k1 is moved by -0.03 to +0.03, on the real chains and on 300 synthetic straight lines (0.3 px
noise, rounded to whole pixels) through the cam0 model; C2 again with COLMAP's principal point replaced by Kalibr's;
vignetting (mean brightness by distance from the principal point, relative to the centre); colour balance R/G and B/G
per camera over time.

History. A check C1 asked for the k1 scan on the real chains to be smallest within 0.005 of Kalibr's k1. In the smoke
run (2 images per camera) the minimum fell at the end of the scan, +0.03, on all three cameras. The synthetic lines,
added afterwards, have their minimum at 0 but a score that changes by only 0.03 px across the whole scan, so no
tolerance of 0.005 could have been resolved. C1 was set without computing its sensitivity; it is withdrawn and the
scan is reported instead. C2 failed on cam1 and cam2 in the same smoke run; the principal-point swap tests its cause.
The first version measured straightness in pinhole pixels, which grow towards the image edge; the great circle
replaces it.
Writes lines.json and figure.webp (cam0: one image raw and undistorted, with its straightest chains drawn).
SMOKE (--smoke): 2 images per camera.
"""
import io, json, sys, zipfile
from pathlib import Path
import numpy as np
from scipy import ndimage
from recon3d.camera import Fisheye
from recon3d.spires import ROOT, seq_dir
from recon3d.runrec import RunRecord

DK = np.round(np.arange(-0.03, 0.0301, 0.005), 3)


def chains(gray, cam):
    from skimage.feature import canny
    e = canny(gray, sigma=2.0, low_threshold=0.8, high_threshold=0.9, use_quantiles=True)
    nb = ndimage.convolve(e.astype(np.int8), np.ones((3, 3), np.int8), mode="constant") - e
    e &= nb <= 2
    lab, n = ndimage.label(e, structure=np.ones((3, 3)))
    out = []
    for sl, i in zip(ndimage.find_objects(lab), range(1, n + 1)):
        r, c = np.nonzero(lab[sl] == i)
        if len(r) < 80:
            continue
        uv = np.c_[c + sl[1].start, r + sl[0].start].astype(float)
        a = pin(cam, uv); s = np.linalg.svd(a - a.mean(0), compute_uv=False)
        if 2 * s[0] / np.sqrt(len(a)) * np.sqrt(3) >= 150:                     # extent of a uniform segment: sd * sqrt(12)
            out.append(uv)
    return out


def pin(cam, uv):
    r = cam.unproject(uv); return r[:, :2] / r[:, 2:] * cam.fx


def straight(cam, uv):
    """RMS angular distance (times f, in px) of the chain's rays from their best-fit great circle."""
    r = cam.unproject(uv); return float(np.linalg.svd(r, compute_uv=False)[2] / np.sqrt(len(r)) * cam.fx)


def raw_rms(uv):
    return float(np.linalg.svd(uv - uv.mean(0), compute_uv=False)[1] / np.sqrt(len(uv)))


def synthetic(cam, rng, n=300):
    out = []
    while len(out) < n:
        p0 = rng.uniform([-4, -3, 2], [4, 3, 6]); d = rng.normal(size=3); d /= np.linalg.norm(d)
        X = p0 + np.linspace(-1.5, 1.5, 400)[:, None] * d; uv = cam.project(X)
        ok = (uv[:, 0] > 0) & (uv[:, 0] < cam.w) & (uv[:, 1] > 0) & (uv[:, 1] < cam.h) & (X[:, 2] > 0.3); uv = uv[ok]
        if len(uv) >= 80 and np.linalg.norm(uv[-1] - uv[0]) >= 200:
            out.append(np.round(uv + rng.normal(0, 0.3, uv.shape)))
    return out


def colmap_cams(path):
    d = json.loads(Path(path).read_text()); out = {}
    for f in d["frames"]:
        c = int(f["file_path"].split("_cam")[1][0])
        out.setdefault(c, Fisheye(f["fl_x"], f["fl_y"], f["cx"], f["cy"], [f["k1"], f["k2"], f["k3"], f["k4"]], f["w"], f["h"]))
    return out


def main(out, smoke):
    from PIL import Image
    out = Path(out) / ("smoke" if smoke else "full"); seq = seq_dir("kb04"); N = 2 if smoke else 30
    tj = seq / "processed/colmap/transforms_colmap.json"
    with RunRecord(out, dict(images_per_camera=N, dk=DK.tolist()), [seq / "raw/images.zip", tj] + [ROOT / f"calibration/cam{c}.yaml" for c in range(3)]) as rec:
        z = zipfile.ZipFile(seq / "raw/images.zip"); names = sorted(n for n in z.namelist() if n.endswith(".jpg")); col = colmap_cams(tj)
        res = dict(cameras={}); fig = None
        for c in range(3):
            cam = Fisheye.from_yaml(ROOT / f"calibration/cam{c}.yaml"); cm = col[c]
            u, v = np.meshgrid(np.arange(0, cam.w, 20), np.arange(0, cam.h, 20)); g = np.c_[u.ravel(), v.ravel()].astype(float)
            d = np.linalg.norm(cm.project(cam.unproject(g)) - g, axis=1)
            C2 = dict(p95_px=float(np.percentile(d, 95)), max_px=float(d.max()), PASS=bool(np.percentile(d, 95) <= 3))
            mine = [n for n in names if n.startswith(f"cam{c}/")]; pick = [mine[i] for i in np.linspace(0, len(mine) - 1, N).astype(int)]
            ch, acc, cnt, rgb = [], None, 0, []
            for n in pick:
                im = np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB"), dtype=np.float64) / 255
                gray = im @ [0.299, 0.587, 0.114]; acc = gray if acc is None else acc + gray; cnt += 1
                rgb.append(im.reshape(-1, 3).mean(0))
                cc = chains(gray, cam); ch += cc
                if c == 0 and n == pick[len(pick) // 2]:
                    fig = (im, cc, cam)
            scan = lambda qs: [float(np.percentile([straight(cam.with_k(cam.k + [dk, 0, 0, 0]), q) for q in qs], 25)) for dk in DK]
            scores = scan(ch); syn = scan(synthetic(cam, np.random.default_rng(c)))
            k1scan = dict(chains=len(ch), real_px=scores, real_argmin=float(DK[int(np.argmin(scores))]), synthetic_px=syn, synthetic_argmin=float(DK[int(np.argmin(syn))]))
            sw = Fisheye(cm.fx, cm.fy, cam.cx, cam.cy, cm.k, cm.w, cm.h); d2 = np.linalg.norm(sw.project(cam.unproject(g)) - g, axis=1)
            C2.update(p95_px_with_kalibr_principal_point=float(np.percentile(d2, 95)), principal_point_diff_px=[cm.cx - cam.cx, cm.cy - cam.cy])
            raw = [raw_rms(q) for q in ch]; kal = [straight(cam, q) for q in ch]; clm = [straight(cm, q) for q in ch]
            prc = lambda x: [float(np.percentile(x, p)) for p in (10, 25, 50)]
            # vignetting: mean brightness by distance from the principal point, relative to r < 100 px
            yy, xx = np.mgrid[:cam.h, :cam.w]; rr = np.hypot(xx - cam.cx, yy - cam.cy); mean = acc / cnt; c0 = mean[rr < 100].mean()
            vig = {int(r0): float(mean[(rr >= r0) & (rr < r0 + 50)].mean() / c0) for r0 in range(0, 900, 50) if ((rr >= r0) & (rr < r0 + 50)).any()}
            rgb = np.array(rgb)
            res["cameras"][f"cam{c}"] = dict(kalibr=dict(f=[cam.fx, cam.fy], c=[cam.cx, cam.cy], k=cam.k.tolist()), colmap=dict(f=[cm.fx, cm.fy], c=[cm.cx, cm.cy], k=cm.k.tolist()),
                                             chain_rms_p10_p25_p50=dict(raw=prc(raw), kalibr=prc(kal), colmap=prc(clm)), vignetting=vig,
                                             rg=[float(np.percentile(rgb[:, 0] / rgb[:, 1], p)) for p in (5, 50, 95)], bg=[float(np.percentile(rgb[:, 2] / rgb[:, 1], p)) for p in (5, 50, 95)],
                                             images=len(pick), k1scan=k1scan, C2=C2)
        res["PASS"] = bool(all(v["C2"]["PASS"] for v in res["cameras"].values())); rec.extra["PASS"] = res["PASS"]
        (out / "lines.json").write_text(json.dumps(res, indent=1))
        if fig:
            figure(*fig, out / "figure.webp")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("vignetting",)} for k, v in res["cameras"].items()}, indent=1)); print("PASS", res["PASS"])


def figure(im, ch, cam, dst):
    """Raw image and a pinhole image of focal length 0.75 f, side by side at half size; the 40 straightest chains drawn
    in both."""
    from PIL import Image, ImageDraw
    f = 0.75 * cam.fx; m = cam.pinhole_map(f, cam.w, cam.h)
    und = np.stack([ndimage.map_coordinates(im[..., k], [m[..., 1], m[..., 0]], order=1, cval=1.0) for k in range(3)], -1)
    A = Image.fromarray((im * 255).astype(np.uint8)); B = Image.fromarray((np.clip(und, 0, 1) * 255).astype(np.uint8))
    da, db = ImageDraw.Draw(A), ImageDraw.Draw(B)
    for q in sorted(ch, key=lambda q: straight(cam, q))[:40]:
        q = q[np.argsort(pin(cam, q) @ np.linalg.svd(pin(cam, q) - pin(cam, q).mean(0))[2][0])]
        r = cam.unproject(q); p = r[:, :2] / r[:, 2:] * f + [(cam.w - 1) / 2, (cam.h - 1) / 2]
        da.line([tuple(x) for x in q[::3]], fill=(244, 114, 48), width=5); db.line([tuple(x) for x in p[::3]], fill=(244, 114, 48), width=5)
    W = Image.new("RGB", (cam.w * 2 + 40, cam.h), (255, 255, 255)); W.paste(A, (0, 0)); W.paste(B, (cam.w + 40, 0))
    W.resize((W.width // 2, W.height // 2), Image.LANCZOS).save(dst, "WEBP", quality=85, method=6)


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
