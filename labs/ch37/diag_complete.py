"""Is the temporal completion better because of its method or because it has more input? (Section 37.5)

    python -W error -m labs.ch37.diag_complete OUT_DIR [--smoke]

complete.py compares nearest and linear on one sweep's even rings with "temporal": nearest on the even rings of every sweep
within 1 s. Two things change at once. The missing cell is linear interpolation on the temporal input. Everything else is
complete.py's: images, input, held-out rings, pixels scored. Scores only against the held-out returns, so no survey is read.

Bookkeeping, or nothing below is used: the three published methods give the held-out numbers of complete.json again, image
by image, exactly.
Questions and rules, written before the first run (paired over images, bootstrap standard error over images):
 Q1 what the input is worth: nearest on temporal minus nearest on one sweep, and linear on temporal minus linear on one sweep.
 Q2 what the method is worth at each input: linear minus nearest, on one sweep and on the temporal input.
 An effect is claimed beyond 3 standard errors of the mean difference of image medians.
Prediction: more input helps nearest far more than linear; on the temporal input linear still beats nearest.
Limit: half the rings are held out, so the errors are those of a sensor with 32 rings, not of the full 64 (corrected on 23 December; it said 64 and 128).
SMOKE (--smoke): the 36 images of complete.py's smoke run.
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from labs.ch37 import complete as C
from recon3d.runrec import RunRecord
from recon3d.spires import T_BASE_LIDAR, T_CAM_LIDAR, interp, seq_dir, tum

METHODS = ("nearest", "linear", "temporal", "linear_temporal")


def image(job):
    c, ti = job; G = C._G; cam, S, ts, T = G["cams"][c], G["S"], G["ts"], G["T"]; Tc = T_CAM_LIDAR[c] @ np.linalg.inv(T_BASE_LIDAR) @ np.linalg.inv(interp(ts, T, [ti])[0])
    P, odd = C.returns(S, ts, T, ti, 0.05); uv, r, i = C.to_pixels(cam, Tc, P); odd = odd[i]; P2, odd2 = C.returns(S, ts, T, ti, 1.0); uv2, r2, i2 = C.to_pixels(cam, Tc, P2); odd2 = odd2[i2]
    if (~odd).sum() < 100 or odd.sum() < 100:
        return None
    one, many = (uv[~odd], r[~odd]), (uv2[~odd2], r2[~odd2]); f = dict(nearest=NearestNDInterpolator(*one), linear=LinearNDInterpolator(*one), temporal=NearestNDInterpolator(*many), linear_temporal=LinearNDInterpolator(*many))
    q = uv[odd]; h = np.isfinite(f["linear"](q)); q, t = q[h], r[odd][h]; out = dict(camera=c, t=ti, held=int(h.sum()), input=int((~odd).sum()), input_temporal=int((~odd2).sum()))
    for m, g in f.items():
        e = np.abs(g(q) - t); assert np.isfinite(e).all(), m; out[m] = dict(held_median_m=float(np.median(e)), held_over_10cm=float((e > 0.1).mean()))
    return out


def main(out, smoke):
    tag = "smoke" if smoke else "full"; out = Path(out) / tag; out.mkdir(parents=True, exist_ok=True); tj = seq_dir(C.KEY) / "processed/trajectory/gt-tum.txt"; ts, T = tum(tj)
    ref = json.loads((Path(__file__).resolve().parents[2] / f"results/ch37/complete/{tag}/complete.json").read_text())["rows"]
    with RunRecord(out, dict(smoke=smoke, methods=METHODS), [seq_dir(C.KEY) / "raw/lidar-clouds.zip", tj]):
        t0 = time.time(); C._G.update(cams=C.cameras(), ts=ts, T=T); times = np.arange(ts[0] + 100, ts[0] + 160, C.STEP) if smoke else np.arange(ts[0] + 5, ts[-1] - 5, C.STEP)
        with ProcessPoolExecutor(int(os.environ.get("WORKERS", "4")), mp_context=get_context("fork"), initializer=C._reopen) as pool:
            rows = [r for r in pool.map(image, [(c, float(t)) for t in times for c in range(3)]) if r is not None]
        same = len(rows) == len(ref) and all(a["held"] == b["held"] and a["t"] == b["t"] and all(a[m][k] == b[m][k] for m in C.METHODS for k in a[m]) for a, b in zip(rows, ref)); rng = np.random.default_rng(376)

        def paired(a, b, k="held_median_m"):
            d = np.array([r[a][k] - r[b][k] for r in rows]); return [float(d.mean()), float(np.std([d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]))]

        res = dict(images=len(rows), bookkeeping_PASS=bool(same), methods={m: {k: float(np.median([r[m][k] for r in rows])) for k in rows[0][m]} for m in METHODS}, input=float(np.median([r["input"] for r in rows])), input_temporal=float(np.median([r["input_temporal"] for r in rows])),
                   Q1=dict(nearest=paired("temporal", "nearest"), linear=paired("linear_temporal", "linear")), Q2=dict(one_sweep=paired("linear", "nearest"), temporal=paired("linear_temporal", "temporal")), Q2_over_10cm_temporal=paired("linear_temporal", "temporal", "held_over_10cm"), seconds=time.time() - t0)
        print(json.dumps(res, indent=1), flush=True); (out / "diag_complete.json").write_text(json.dumps(dict(res, rows=rows), indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
