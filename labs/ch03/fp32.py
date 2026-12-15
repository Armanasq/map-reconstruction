"""Chapter 3: single precision at map scale, on real points.

    python -m labs.ch03.fp32 RUN_DIR OUT_DIR [--smoke]

Data: the fused returns of Chapter 1 (accum.npz) and the survey (tls.npz) within 4 m of the doorway of Figure 1.2, in
the site frame the course stores them in (coordinates up to about 200 m). For every return, its nearest survey point
is found once in double precision. The distance to that same point is then computed three ways:
  f64        sqrt(sum((x - y)^2)) in float64, the reference
  f32 diff   the same formula with both points stored as float32
  f32 expand sqrt(|x|^2 + |y|^2 - 2 x.y) in float32, the form brute-force GPU distance routines use because it turns
             the work into a matrix product (PyTorch's cdist does so by default above 25 points)
The whole cloud is also moved so that its centre lies at |c| = 0 (a local origin), 1 km, 10 km and 100 km, the shift
applied in float64 before storing as float32, as a pipeline in a georeferenced frame would.

Criteria, written before running:
 F1 f32 diff: every error is at most sqrt(3) ulp(max |coordinate|) + ulp(distance), the bound from rounding each
    coordinate once. Checked at every shift.
 F2 f32 expand at the site's own coordinates: median error above 1 mm. Prediction: ulp(|x|^2) / (2 d), about 2 cm for
    d = 2.5 cm at |x| = 120 m.
 F3 f32 expand with a local origin: median error below 0.1 mm.
SMOKE (--smoke): every 20th return.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d.runrec import RunRecord
from labs.ch01.facade import C0, Z0


def ulp(x):
    return np.spacing(np.abs(np.asarray(x, np.float32)).astype(np.float32)).astype(np.float64)


def errors(x64, y64):
    ref = np.linalg.norm(x64 - y64, axis=1)
    x, y = x64.astype(np.float32), y64.astype(np.float32)
    diff = np.sqrt(((x - y) ** 2).sum(1, dtype=np.float32)).astype(np.float64)
    xx, yy, xy = (x * x).sum(1, dtype=np.float32), (y * y).sum(1, dtype=np.float32), (x * y).sum(1, dtype=np.float32)
    expand = np.sqrt(np.maximum(xx + yy - np.float32(2) * xy, np.float32(0))).astype(np.float64)
    bound = np.sqrt(3) * ulp(max(np.abs(x64).max(), np.abs(y64).max())) + ulp(ref)
    e_d, e_e = np.abs(diff - ref), np.abs(expand - ref)
    q = lambda e: dict(median_m=float(np.median(e)), p99_m=float(np.percentile(e, 99)), max_m=float(e.max()))
    return ref, dict(f32_diff=q(e_d), f32_expand=q(e_e), f32_diff_within_bound=float(np.mean(e_d <= bound)),
                     expand_zero_share=float(np.mean(expand == 0)))


def main(run, out, smoke):
    run = Path(run); cfg = dict(radius_m=4.0, shifts_m=[0, 1e3, 1e4, 1e5], smoke=smoke)
    out = Path(out) / ("smoke" if smoke else "full")
    with RunRecord(out, cfg, [run / "accum.npz", run / "tls.npz"]) as rec:
        a, t = np.load(run / "accum.npz"), np.load(run / "tls.npz")
        near = lambda p: (np.hypot(p[:, 0] - C0[0], p[:, 1] - C0[1]) < 4.0) & (p[:, 2] > Z0 - 1) & (p[:, 2] < Z0 + 9)
        X = a["xyz"][near(a["xyz"])].astype(np.float64); Y = t["xyz"][near(t["xyz"])].astype(np.float64)
        if smoke: X = X[::20]
        j = cKDTree(Y).query(X, workers=-1)[1]; Yn = Y[j]
        c = np.r_[C0, Z0]; res = dict(n_returns=len(X), n_survey=len(Y), site_coordinate_max_m=float(np.abs(X).max()),
                                       site_norm_median_m=float(np.median(np.linalg.norm(X, axis=1))))
        ref, res["site"] = errors(X, Yn); res["distance_median_m"] = float(np.median(ref))
        res["local"] = errors(X - c, Yn - c)[1]
        d = np.r_[1.0, 1.0, 0.0] / np.sqrt(2)
        res["shifted"] = {f"{s:g}": errors(X - c + s * d, Yn - c + s * d)[1] for s in (1e3, 1e4, 1e5)}
        allf1 = [res["site"], res["local"]] + list(res["shifted"].values())
        res["F1"] = dict(PASS=bool(all(x["f32_diff_within_bound"] == 1.0 for x in allf1)))
        res["F2"] = dict(predicted_m=float(np.spacing(np.float32(res["site_norm_median_m"] ** 2)) / (2 * res["distance_median_m"])),
                         PASS=bool(res["site"]["f32_expand"]["median_m"] > 1e-3))
        res["F3"] = dict(PASS=bool(res["local"]["f32_expand"]["median_m"] < 1e-4))
        res["spacing_m"] = {f"{v:g}": float(np.spacing(np.float32(v))) for v in (1, 10, 100, 200, 1e3, 1e4, 1e5, 1e6)}
        res["PASS"] = bool(res["F1"]["PASS"] and res["F2"]["PASS"] and res["F3"]["PASS"]); rec.extra["PASS"] = res["PASS"]
        (out / "fp32.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("PASS", "F1", "F2", "F3", "n_returns", "n_survey", "site_norm_median_m", "distance_median_m")}))
    for k in ("site", "local"): print(k, res[k])
    for k, v in res["shifted"].items(): print(k, v)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], a[1], "--smoke" in sys.argv)
