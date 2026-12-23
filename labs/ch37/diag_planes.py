"""Linear completion of ranges against planes through the same triangles (Exercise 8 of Chapter 37).

    python -W error -m labs.ch37.diag_planes OUT_DIR [--smoke]

Images, input (even rings of the sweeps within 0.05 s), held-out returns (odd rings) and scored pixels are complete.py's. No survey is read.
Bookkeeping, or nothing below is used: the linear method gives complete.json's held-out numbers again, image by image, exactly.
Known answer: on three planes seen by camera 1 the planes give the range to 1e-9 of itself (the test of the exercise).
Rule, written before the first run of this program: planes are better or worse if the mean paired difference of the image medians is beyond 3 bootstrap
standard errors over images. Seen before the rule was written: 22 images of camera 1, one every 30 s, all with a lower median for planes.
SMOKE (--smoke): the 36 images of complete.py's smoke run.
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay

from labs.ch37 import complete as C
from recon3d.runrec import RunRecord
from recon3d.spires import T_BASE_LIDAR, T_CAM_LIDAR, interp, seq_dir, tum


def planes(cam, uv, r, q):
    """Ranges at pixels q: each ray cut with the plane through the three returns of its triangle; NaN outside."""
    tri = Delaunay(uv); s = tri.find_simplex(q); hit = s >= 0; a, b, c = (r[:, None] * cam.unproject(uv))[tri.simplices[s[hit]]].transpose(1, 0, 2)
    n = np.cross(b - a, c - a); out = np.full(len(q), np.nan); out[hit] = (n * a).sum(1) / (n * cam.unproject(q[hit])).sum(1); return out


def known():
    cam = C.cameras()[1]; g = np.random.default_rng(37); u, v = np.arange(100, 1341, 20.0), np.arange(620, 1061, 40.0); uv = np.stack(np.meshgrid(u, v), -1).reshape(-1, 2) + g.uniform(-1, 1, (len(u) * len(v), 2))
    q = np.c_[g.uniform(130, 1310, 5000), g.uniform(630, 1050, 5000)]; worst = 0.0
    for p in ([0, 0, 1 / 5], [0, 1 / 1.5, 0], [0.1, 0.05, 0.2]):
        true = 1 / (cam.unproject(q) @ p); worst = max(worst, float(np.abs(planes(cam, uv, 1 / (cam.unproject(uv) @ p), q) / true - 1).max()))
    return dict(worst_relative=worst, PASS=worst <= 1e-9)


def image(job):
    c, ti = job; G = C._G; cam = G["cams"][c]; Tc = T_CAM_LIDAR[c] @ np.linalg.inv(T_BASE_LIDAR) @ np.linalg.inv(interp(G["ts"], G["T"], [ti])[0])
    P, odd = C.returns(G["S"], G["ts"], G["T"], ti, 0.05); uv, r, i = C.to_pixels(cam, Tc, P); odd = odd[i]
    if (~odd).sum() < 100 or odd.sum() < 100:
        return None
    L = LinearNDInterpolator(uv[~odd], r[~odd])(uv[odd]); k = np.isfinite(L); B = planes(cam, uv[~odd], r[~odd], uv[odd][k]); out = dict(camera=c, t=ti, held=int(k.sum()), no_plane=int((~np.isfinite(B) | (B <= 0)).sum()))
    for m, x in (("linear", L[k]), ("planes", np.where(np.isfinite(B), B, np.inf))):
        e = np.abs(x - r[odd][k]); out[m] = dict(held_median_m=float(np.median(e)), held_over_10cm=float((e > 0.1).mean()))
    return out


def main(out, smoke):
    name = "smoke" if smoke else "full"; out = Path(out) / name; out.mkdir(parents=True, exist_ok=True); tj = seq_dir(C.KEY) / "processed/trajectory/gt-tum.txt"; ts, T = tum(tj)
    ref = json.loads((Path(__file__).resolve().parents[2] / f"results/ch37/complete/{name}/complete.json").read_text())["rows"]
    with RunRecord(out, dict(smoke=smoke), [seq_dir(C.KEY) / "raw/lidar-clouds.zip", tj]):
        t0 = time.time(); C._G.update(cams=C.cameras(), S=C.Sweeps(C.KEY), ts=ts, T=T)
        with ProcessPoolExecutor(C.W, mp_context=get_context("fork"), initializer=C._reopen) as pool:
            rows = list(pool.map(image, [(r["camera"], r["t"]) for r in ref]))
        same = all(a is not None and a["held"] == b["held"] and all(a["linear"][k] == b["linear"][k] for k in a["linear"]) for a, b in zip(rows, ref))
        rng = np.random.default_rng(378); res = dict(images=len(rows), bookkeeping=dict(PASS=bool(same)), known=known(), no_plane=sum(r["no_plane"] for r in rows), held=sum(r["held"] for r in rows))
        for m in ("linear", "planes"):
            res[m] = {k: float(np.median([r[m][k] for r in rows])) for k in ("held_median_m", "held_over_10cm")}
        for k in ("held_median_m", "held_over_10cm"):
            d = np.array([r["planes"][k] - r["linear"][k] for r in rows]); res[f"planes_minus_linear_{k}"] = [float(d.mean()), float(np.std([d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]))]
        res["images_with_lower_median"] = int(sum(r["planes"]["held_median_m"] < r["linear"]["held_median_m"] for r in rows)); res["seconds"] = time.time() - t0
        print(json.dumps(res, indent=1), flush=True); (out / "diag_planes.json").write_text(json.dumps(res | dict(rows=rows), indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
