"""Do smaller weights for grazing returns help anywhere on the walk? The measurement of Section 18.4 at ten places.

    python -m labs.ch18.ten_places OUT_DIR place N [N ...]     # N = first sweep, one of PLACES
    python -m labs.ch18.ten_places OUT_DIR report
    add --smoke for 20 sweeps instead of 100

At each place 100 sweeps are placed with the reference trajectory, and the 10 m square around the rig is fused with equal weights,
cos, cos^2 and the formula of Section 18.4. The error of a vertex is its signed distance to the plane through the 16 survey points
nearest to it, positive on the sensor's side. The survey is used for nothing else. Ground: normal of that plane within 26 degrees of
the vertical (|n_z| > 0.9). Wall: |n_z| < 0.3. The returns are measured in the same way before any fusion, by slant.
The places were set by the sweep number, every 600 sweeps from 600 to 6000, before any result.

A separate check had run equal weights and cos^2 at these ten places before this program was written, so those two are a repeat
and not blind. Written before the first run of this program:
 K1 (known answer, page) at sweep 3000 the medians of all four weights are those that Section 18.4 prints, to 0.1 mm
 K2 (second method) the error of ground returns, measured as the height above the median of the survey points within 5 cm
    horizontally, agrees with the plane's to 3 mm in the median at every place
 K3 (known answer, constructed) with the survey raised by 20 mm, the median error of the ground returns falls by 20 mm +- 1 mm
 P1 cos and the formula, too, give a larger median |error| than equal weights at eight places or more
 P2 the ground stays below the survey at all ten places with every weight
Writes place_N.json and report.json.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as SP
from recon3d.pcd import read_pcd, xyz
from recon3d.register import normals
from recon3d.tsdf import facing, fuse, mesh

PLACES = tuple(range(600, 6001, 600)); V, SIDE = 0.05, 10.0
SLANTS = (0, 30, 60, 75, 80, 90); S_R, S_T, S_A = 0.012, 0.010, np.radians(0.1)


def printed():
    """Median error and median |error| (mm) that the stored output of Section 18.4 shows."""
    import re
    f = next(Path("docs/_freeze/18-truncated-signed-distance-fusion").glob("18-04*/execute-results/html.json"))
    text = json.loads(f.read_text())["result"]["markdown"]; out = {}
    for name, key in (("equal", "equal"), ("cos", "cos"), ("cos^2", "cos2"), ("formula", "formula")):
        m = re.search(rf"^{re.escape(name)} +[\d,]+ +(-?[\d.]+) +([\d.]+) mm", text, re.M); out[key] = (float(m[1]), float(m[2]))
    return out


def survey_near(lo):
    a = read_pcd(SP.tls_path("kb04")); m = np.ones(len(a), bool)
    for ax, l in zip("xy", lo * V):
        m &= (a[ax] > l - 0.5) & (a[ax] < l + SIDE + 0.5)
    return xyz(a[m]).astype(float)


def plane_error(tree, G, v, front):
    """Signed distance (m) of v from the survey's local plane and the plane's |n_z|, NaN where the survey has none."""
    near, i = tree.query(v, k=16, distance_upper_bound=0.10, workers=2); ok = np.isfinite(near).all(1); X = G[i[ok]]; X0 = X.mean(1, keepdims=True)
    n = np.linalg.eigh(np.einsum("nki,nkj->nij", X - X0, X - X0))[1][:, :, 0]; n *= np.sign(np.sum(n * (front[ok] - v[ok]), 1))[:, None]
    e, up = np.full(len(v), np.nan), np.full(len(v), np.nan); e[ok] = np.sum(n * (v[ok] - X0[:, 0]), 1); up[ok] = np.abs(n[:, 2]); return e, up


def med(x, least=100):
    return round(float(1000 * np.median(x)), 2) if len(x) >= least else None


def place(out, start, smoke):
    count = 20 if smoke else 100; ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); sweeps = SP.Sweeps("kb04")
    mid = SP.interp(ts, T, [sweeps.t[start + 50]])[0][:3, 3]; lo = np.floor((mid[:2] - SIDE / 2) / V).astype(np.int64); hi = lo + round(SIDE / V); parts = []
    for i in range(start, start + count):
        a = sweeps[i]; q = SP.deskew(a[~SP.dual_duplicate_mask(a)], ts, T); r = np.c_[q["o"], q["p"]]
        parts.append(r[np.all((r[:, 3:5] >= lo * V - 0.4) & (r[:, 3:5] < hi * V + 0.4), 1)])
    R = np.concatenate(parts); O, P = R[:, :3], R[:, 3:]; del parts, R
    if not np.isfinite(O).all(): raise ValueError("a return without a pose")
    G = survey_near(lo); tree = cKDTree(G)
    cell, inv, n = np.unique(np.floor(P / V).astype(np.int64), axis=0, return_inverse=True, return_counts=True); inv = inv.ravel()
    centre = np.stack([np.bincount(inv, P[:, j]) for j in range(3)], 1) / n[:, None]; cos = facing(O, P, normals(centre)[inv]); far = np.linalg.norm(P - O, axis=1)
    w = {"equal": None, "cos": cos, "cos2": cos**2, "formula": cos / ((S_R * cos) ** 2 + S_T**2 + S_A**2 * far**2 * (1 - cos**2))}
    res = dict(start=start, sweeps=count, returns=len(P), survey_points=len(G), maps={}, slants=[]); probe = cKDTree(P)
    for name, x in w.items():
        v, f = mesh(*fuse(O, P, weight=x), lo, hi); e, up = plane_error(tree, G, v, O[probe.query(v, workers=2)[1]]); h = np.isfinite(e)
        res["maps"][name] = dict(triangles=len(f), median=med(e[h]), median_abs=med(np.abs(e[h])), ground=med(e[h & (up > 0.9)], 300), wall=med(e[h & (up < 0.3)], 300))
    pick = np.random.default_rng(6).choice(len(P), min(len(P), 60_000), replace=False); e, up = plane_error(tree, G, P[pick], O[pick]); g = np.isfinite(e) & (up > 0.9); slant = np.degrees(np.arccos(np.clip(cos[pick], 0, 1)))
    for a, b in zip(SLANTS[:-1], SLANTS[1:]):
        s = g & (slant >= a) & (slant < b); res["slants"].append(dict(slant=[a, b], returns=int(s.sum()), median=med(e[s]), median_range_m=round(float(np.median(far[pick][s])), 2) if s.any() else None))
    # K2: the same error as a height difference, no plane and no normal
    X = P[pick][g]; hits = cKDTree(G[:, :2]).query_ball_point(X[:, :2], 0.05, workers=2); dz = np.array([x[2] - np.median(z[np.abs(z - x[2]) < 0.10]) if len(z := G[i, 2]) and (np.abs(z - x[2]) < 0.10).any() else np.nan for x, i in zip(X, hits)])
    up_e, _ = plane_error(cKDTree(G + [0, 0, 0.02]), G + [0, 0, 0.02], X, O[pick][g])
    res["K2"] = dict(plane=med(e[g]), height=med(dz[np.isfinite(dz)])); both = np.isfinite(up_e); res["K3"] = dict(before=med(e[g][both]), after=med(up_e[both]))
    (out / f"place_{start}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res), flush=True)


def report(out, smoke):
    D = [json.loads((out / f"place_{s}.json").read_text()) for s in PLACES if (out / f"place_{s}.json").exists()]
    if not smoke and len(D) != len(PLACES): raise SystemExit("places missing")
    m = lambda d, k, q: d["maps"][k][q]; res = dict(places=[d["start"] for d in D]); others = ("cos", "cos2", "formula")
    at = next(d for d in D if d["start"] == 3000); page = printed()
    res["K1"] = dict(page=page, here={k: (m(at, k, "median"), m(at, k, "median_abs")) for k in page})
    if not smoke: res["K1"]["PASS"] = all(abs(a - b) <= 0.1 for k in page for a, b in zip(page[k], res["K1"]["here"][k]))
    res["K2"] = dict(largest_gap_mm=max(abs(d["K2"]["plane"] - d["K2"]["height"]) for d in D)); res["K2"]["PASS"] = res["K2"]["largest_gap_mm"] <= 3
    fell = [d["K3"]["before"] - d["K3"]["after"] for d in D]; res["K3"] = dict(fell_mm=fell, PASS=all(abs(x - 20) <= 1 for x in fell))
    res["worse_than_equal"] = {k: dict(places=sum(m(d, k, "median_abs") > m(d, "equal", "median_abs") for d in D), by_mm=[round(m(d, k, "median_abs") - m(d, "equal", "median_abs"), 2) for d in D]) for k in others}
    res["ground_mm"] = {k: [m(d, k, "ground") for d in D] for k in ("equal", *others)}; res["wall_mm"] = {k: [m(d, k, "wall") for d in D] for k in ("equal", *others)}
    res["returns_by_slant_mm"] = {f"{a}-{b}": [d["slants"][i]["median"] for d in D] for i, (a, b) in enumerate(zip(SLANTS[:-1], SLANTS[1:]))}
    res["P1"] = all(res["worse_than_equal"][k]["places"] >= 8 for k in ("cos", "formula")); res["P2"] = all(x is not None and x < 0 for v in res["ground_mm"].values() for x in v)
    (out / "report.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; smoke = "--smoke" in sys.argv; out = Path(a[0]) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True)
    if a[1] == "report":
        report(out, smoke)
    else:
        for n in a[2:]:
            if int(n) not in PLACES: raise SystemExit(f"{n} is not one of {PLACES}")
            t0 = time.time(); place(out, int(n), smoke); print(f"{time.time() - t0:.0f} s", file=sys.stderr, flush=True)
