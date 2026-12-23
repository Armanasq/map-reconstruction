"""What the occlusion test of colour.py lets through behind near surfaces, and what a test closed over the map's
spacing changes.

    python -W error -m labs.ch37.diag_cell OUT_DIR --known     known answers
    python -W error -m labs.ch37.diag_cell OUT_DIR --causes    why the corrected rule failed two of them
    python -W error -m labs.ch37.diag_cell OUT_DIR --smoke     the 60 s of colour.py's smoke run
    python -W error -m labs.ch37.diag_cell OUT_DIR --full      the whole walk

Fault: the published rule keeps the nearest range in cells of 4 x 4 px. Its check C2 samples the near square every 2 cm;
the map has one point per 5 cm voxel. At 697 px focal length two points 5 cm apart are more than 4 px apart nearer than
0.05 x 697 / 4 = 8.7 m, so cells between them stay empty and the points behind them pass.

Corrected rule, derived from the map's construction and not adjusted to any result below (colour.py, --closed):
 1. A place on a surface lies in some 5 cm voxel, and that voxel holds a map point: the nearest map point is at most
    rho = sqrt(3) x 5 cm = 8.7 cm away. From range r that is at most asin(rho / r). Draw every point as a disc of that
    angular radius and the surface has no hole.
 2. Discs also widen the outline of a surface by rho and pull a sloping surface towards the camera. A morphological
    closing takes that back: a point is hidden only if every pixel within the same radius of its own pixel is covered
    by something nearer than the point minus the tolerance (0.10 m or 2 %, as before). For a plane, however steep, the
    pixels on the far side of the point are covered only by points further away, so a plane never hides itself.

PART A, known answers (criteria and predictions written before the first run)
 A1 C2's square (1 x 1 m) at 1 to 15 m on a 5 cm grid, a wall 5 m behind it on a 2 cm grid. By similar triangles a wall
    point is hidden iff its ray meets the square. Criterion for the corrected rule, C2's own at every range: at most 1 %
    of the hidden points pass and at least 99 % of the others are kept.
 A2 The same with the square sampled as the map is: dense random points, first point of each 5 cm voxel. The samples stop
    short of the square's edge by up to a voxel, so the hidden region is known exactly only for rays that meet the square
    further than rho plus the rounding (2 sqrt(2) px) from its edge. Criterion: none of those passes, and at least 99 % of
    the others are kept.
 A3 A ground plane 1.5 m below a level camera, sampled as the map is, out to 30 m. Nothing is hidden. Criterion: at least
    99 % of the points are kept.
 Predictions for the published rule: A1 fails at every range below 8.7 m and passes above it; A2 also leaks somewhat above
 8.7 m, because two samples in neighbouring voxels can be 10 cm apart; A3 fails.
 A4 (a count, no criterion) the hands-on page's image, where the published rule removes 3,205 of 36,189 points.

First run of part A (kept in known_1.json): A2 passes at every range; A1 fails (1.5 to 2.8 % of the hidden points pass at
 1, 1.5, 2, 3, 4, 7 and 9 m, none of them deep behind the square) and A3 fails (96.8 % kept). The criteria stay. Cause test, --causes,
 rule written before it ran:
 H_pixel: the rule works on whole pixels. (i) On the ground at 30 m one pixel spans r^2 / (h f) = 900 / (1.5 x 697) = 0.86 m
  of range, more than the tolerance of 0.60 m, and the points and discs are rounded to pixels. (ii) At the square's edge the
  closing leaves a scallop between two samples of depth s = R - sqrt(R^2 - (half the spacing)^2), plus up to one pixel.
 Supported if, with the image computed at twice the resolution (0.43 m per pixel, below the tolerance), A3 keeps at least
 99 %, and at least 90 % of the points A3 removes at the first resolution are further than 20 m (where a pixel spans more
 than 0.38 m against a tolerance of 0.40 m); and if in A1, at both resolutions, every hidden point that passes lies within
 s plus one pixel of the square's edge. Refuted otherwise, each half by itself.

Result (causes.json, run on the first version of the rule): the ground half is supported (at twice the resolution nothing
 is removed; at the first resolution everything removed lies beyond 20 m). The edge half is refuted at 1 m, where points pass
 4.7 px inside the edge against a bound of 3.5 (the bound took one disc radius for the whole square); from 1.5 m on it holds.
Second version of the rule, both changes from the geometry above and the criteria of A1 to A3 unchanged: the depth image has
2 x 2 pixels per image pixel, and the second radius of the closing is smaller by the depth of the scallop (colour.py,
closed_image). Prediction: A3 passes; A1 passes except perhaps at 1 m.

PART B, the real map (same map, images and views as colour.py; only the test differs)
 B0 bookkeeping: with no test and with the published rule this script must give colour.json again: same map points, images
    and coloured points (within 10), medians and percentiles within 0.01 grey levels. If not, nothing below is used.
 B1 of the up to six views the published rule stores per point, the share the corrected rule calls hidden; points that lose
    every view, points that gain one, points whose colour changes, and by how much (mean over R, G, B, 0-255).
 B2 the chapter's comparison with the survey's colours (evaluation only), on the points coloured under all three
    settings, with the gain and offset fitted as published (on the published rule): paired difference corrected minus
    published, bootstrap over 10 m blocks. An effect is claimed beyond 3 standard errors.
 B3 which rule is right about visibility, decided by geometry that is not the map's: in every 5th image (smoke) or every
    20th (full) the 1 cm survey is projected too (closed over 2 cm). A map point is hidden if the survey has a surface in
    front of it by more than max(0.5 m, 5 %), seen if it has none in front by more than max(0.10 m, 2 %), undecided
    otherwise. Counted for both rules: hidden points kept, seen points removed.
 The first smoke run showed both rules keeping about as many hidden points, so before the full run plain counts were added
 (no criterion): points kept or removed by both, and the hidden points whose survey surface in front is nearer than 8.7 m.
 Predictions: B1 fewer than 1 % of the points lose every view, fewer than 10 % change by more than 10 levels. B2 the
 corrected rule lowers the residual at the 90th percentile, by less than the published test gained over no test (3.41 in the
 full run). B3 rule: the corrected test is better on the real map if it keeps at most half as many hidden points and does not
 remove more seen points; otherwise the page says what it trades.

PART C, added on 23 December after a review of the pages and after the results of part B on the smoke amount and the first
half of the full run (its views, settings and B1) were known. Written before any run of it.
 C1 a tolerance that knows the slope. Two rays delta apart meet a plane seen at angle theta from its normal at ranges that
    differ by r (1 - 1 / (cos delta + tan theta sin delta)). Within one 4 x 4 cell delta is at most the cell's diagonal over the
    camera's scale. Variant "slope": the published cells, with this term (theta from the map's own normals, 32 neighbours
    within 25 cm) added to the published tolerance. It repairs planes hiding themselves and leaves the gaps between points.
    Criteria: those of part A and the rule of B3, unchanged, in the place of the corrected rule. Predictions: A3 passes; A1 fails
    below 8.7 m as the published rule does; in B3 it removes at most half as many seen points as the published rule and
    keeps more hidden ones, so B3's rule is not met.
 C2 the survey's colours without favour: gain and offset fitted for each setting by itself on one half of the 10 m blocks and
    scored on the other half, then the reverse. Rule: the published run's claim (the test lowers the residual) stands if
    cell minus none is below zero by more than 3 standard errors at the median or the 90th percentile.
 C3 agreement of two views at equal gaps: only points whose two compared views lie equally far apart in time (within 0.5 s) in
    both settings. Rule: the longer gap explains the failed prediction of the published run if cell minus none at the median is
    then within 3 standard errors of zero; it does not if it stays above.
    Found later: most of these points show the same two images under both settings, so their difference is zero by construction.
    diag_colour.py (Q5) repeats the comparison without them.
"""
import io, json, os, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.spatial import cKDTree

from labs.ch37 import colour as CO
from recon3d import geom, spires as SP
from recon3d.pcd import read_pcd
from recon3d.runrec import RunRecord

V = CO.VOX; RHO = np.sqrt(3) * V; THREADS = 4; RANGES = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0)
RULES = {"none": (False, None), "cell": (True, None), "closed": (True, V), "slope": None}; TESTS = ("cell", "closed", "slope")


# ---------------------------------------------------------------- part A
def scene(z, sampling, rng):
    """(wall points, square points, wall ray's meeting point with the square's plane) for a square at range z."""
    half = 0.5 * (z + 5) / z + 2; g = np.arange(-half, half + 1e-9, 0.02); X, Y = np.meshgrid(g, g); wall = np.c_[X.ravel(), Y.ravel(), np.full(X.size, z + 5)]
    if sampling == "grid":
        b = np.arange(-10, 11) * V; X, Y = np.meshgrid(b, b); sq = np.c_[X.ravel(), Y.ravel(), np.full(X.size, z)]
    else:
        sq = np.c_[rng.uniform(-0.5, 0.5, (40000, 2)), np.full(40000, z)]; sh = rng.uniform(0, V, 3); sq = CO.O.voxel_down(sq + sh, V) - sh
    return wall, sq, np.abs(wall[:, :2] * z / (z + 5)).max(1)


def normals(P):
    return geom.local_pca(P, cKDTree(P))[1].astype(np.float32)


def visible_slope(cam, P, n):
    """Points kept by the published 4 x 4 pixel cells with the slope term of part C; n: normals in the camera's frame."""
    ok, uv = CO.visible(cam, P, False); q = P[ok]; d = np.linalg.norm(q, axis=1); px = (uv // CO.CELL).astype(np.int64); cell = px[:, 1] * ((cam.w + CO.CELL - 1) // CO.CELL) + px[:, 0]
    near = np.full(cell.max() + 1 if len(cell) else 0, np.inf); np.minimum.at(near, cell, d); c = np.clip(np.abs(np.einsum("ij,ij->i", q, n[ok])) / d, 1e-6, 1.0); tan = np.sqrt(1 - c * c) / c
    delta = np.sqrt(2) * CO.CELL * CO.FINE / (CO.pixel_radius(cam, q, V) - np.sqrt(2)) * np.arcsin(np.minimum(1.0, RHO / d)); slope = d * (1 - 1 / (np.cos(delta) + tan * np.sin(delta)))
    return ok[d <= near[cell] + np.maximum(CO.TOL, CO.TOL_REL * d) + np.maximum(slope, 0)]


def kept(cam, P, rule, n=None):
    """n: normals in the camera's frame, for the slope rule only (computed from P when not given)."""
    m = np.zeros(len(P), bool); m[visible_slope(cam, P, normals(P) if n is None else n) if rule == "slope" else CO.visible(cam, P, *RULES[rule])[0]] = True; return m


def ground(rng, h=1.5, reach=30.0):
    n = int(2 * reach * reach / V ** 2 * 8); p = np.c_[rng.uniform(-reach, reach, n), np.full(n, h), rng.uniform(0.2, reach, n)]
    return CO.O.voxel_down(p, V)


def known():
    cam = CO.cameras()[1]; rng = np.random.default_rng(372); out = dict(focal_px=cam.fx, A1=[], A2=[])
    for name, sampling in (("A1", "grid"), ("A2", "voxel")):
        for z in RANGES:
            wall, sq, a = scene(z, sampling, rng); P = np.vstack([wall, sq]); nw = len(wall); seen = kept(cam, P, "none")[:nw]
            hid = (a <= 0.5 + 1e-9) & seen; opn = (a > 0.5 + 1e-9) & seen; deep = hid & (a < 0.5 - RHO - 2 * np.sqrt(2) * z / cam.fx); row = dict(range_m=z, hidden=int(hid.sum()), hidden_deep=int(deep.sum()), open=int(opn.sum()))
            for rule in TESTS:
                k = kept(cam, P, rule)[:nw]; leak = int((k & hid).sum()); ld = int((k & deep).sum()); ok = float((k & opn).sum() / opn.sum())
                row[rule] = dict(leak=leak, leak_share=leak / int(hid.sum()), leak_deep=ld, open_kept=ok,
                                 PASS=bool((leak <= 0.01 * hid.sum() if name == "A1" else ld == 0) and ok >= 0.99))
            out[name].append(row); print(name, z, "hidden", row["hidden"], "| cell", row["cell"], "| closed", row["closed"], flush=True)
    G = ground(rng); a = kept(cam, G, "none"); out["A3"] = dict(points=int(a.sum()))
    for rule in TESTS:
        s = float((kept(cam, G, rule) & a).sum() / a.sum()); out["A3"][rule] = dict(kept=s, PASS=bool(s >= 0.99))
    print("A3", out["A3"], flush=True)
    out["PASS"] = bool(all(r["closed"]["PASS"] for r in out["A1"] + out["A2"]) and out["A3"]["closed"]["PASS"])
    out["published_rule_PASS"] = bool(all(r["cell"]["PASS"] for r in out["A1"] + out["A2"]) and out["A3"]["cell"]["PASS"])
    print("PASS (corrected rule)", out["PASS"], "| published rule", out["published_rule_PASS"], flush=True); return out


def finer(cam, f):
    """The same camera with f x f pixels in the place of each one."""
    from recon3d.camera import Fisheye
    return Fisheye(cam.fx * f, cam.fy * f, (cam.cx + 0.5) * f - 0.5, (cam.cy + 0.5) * f - 0.5, cam.k, cam.w * f, cam.h * f)


def causes():
    """On the first version of the rule: whole pixels (of the camera, and of one twice as fine) and equal radii."""
    rng = np.random.default_rng(372); base = CO.cameras()[1]; CO.FINE, CO.SECOND = 1, 1.0; G = ground(rng); r = np.linalg.norm(G, axis=1); out = dict(A3={}, A1={})
    for f in (1, 2):
        cam = finer(base, f); a = kept(cam, G, "none"); gone = a & ~kept(cam, G, "closed")
        out["A3"][f"x{f}"] = dict(kept=float(1 - gone.sum() / a.sum()), removed=int(gone.sum()), **(dict(removed_beyond_20m=float((r[gone] > 20).mean()), removed_range_p5_p50=np.percentile(r[gone], [5, 50]).tolist()) if gone.any() else {}))
        rows = []
        for z in RANGES:
            wall, sq, m = scene(z, "grid", rng); k = kept(cam, np.vstack([wall, sq]), "closed")[:len(wall)]; hid = m <= 0.5 + 1e-9; L = k & hid; R = cam.fx * np.arcsin(RHO / z) + np.sqrt(2); h = V / 2 * cam.fx / z
            rows.append(dict(range_m=z, leak_share=float(L.sum() / hid.sum()), deepest_px=float((0.5 - m[L]).max() * cam.fx / z) if L.any() else 0.0, bound_px=float(R - np.sqrt(R * R - h * h) + 1)))
        out["A1"][f"x{f}"] = rows
    out["ground_supported"] = bool(out["A3"]["x2"]["kept"] >= 0.99 and out["A3"]["x1"]["removed_beyond_20m"] >= 0.9)
    out["edge_supported"] = bool(all(q["deepest_px"] <= q["bound_px"] for v in out["A1"].values() for q in v)); print(json.dumps(out, indent=1)); return out


def handson_image():
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); S = SP.Sweeps("kb04"); cam = CO.cameras()[1]
    with zipfile.ZipFile(SP.seq_dir("kb04") / "raw/images.zip") as z:
        t = np.array(sorted(float(Path(n).stem) for n in z.namelist() if n.startswith("cam1/") and n.endswith(".jpg")))
    ti = t[np.argmin(np.abs(t - (ts[0] + 130)))]; Tc = SP.T_CAM_LIDAR[1] @ np.linalg.inv(SP.T_BASE_LIDAR) @ np.linalg.inv(SP.interp(ts, T, [ti])[0])
    M = CO.build_map(S, ts, T, ti - 5, ti + 5); Pc = M @ Tc[:3, :3].T + Tc[:3, 3]; k = {r: kept(cam, Pc, r) for r in RULES}
    return dict(projecting=int(k["none"].sum()), removed_cell=int((k["none"] & ~k["cell"]).sum()), removed_closed=int((k["none"] & ~k["closed"]).sum()),
                removed_both=int((k["none"] & ~k["cell"] & ~k["closed"]).sum()),
                removed_slope=int((k["none"] & ~k["slope"]).sum()), removed_slope_and_closed=int((k["none"] & ~k["slope"] & ~k["closed"]).sum()))


# ---------------------------------------------------------------- part B
class Blocks:
    """Points sorted into 10 m squares, so that a view only touches those within reach of its camera."""

    def __init__(self, P, size=10.0):
        n, cut = len(P), range(0, len(P), 4_000_000); sq = lambda s: np.floor(P[s:s + 4_000_000, :2] / size).astype(np.int64)
        self.lo = np.min([sq(s).min(0) for s in cut], 0); self.ny = int(max(sq(s)[:, 1].max() for s in cut) - self.lo[1]) + 1; key = np.empty(n, np.int32)
        for s in cut:
            b = sq(s) - self.lo; key[s:s + len(b)] = b[:, 0] * self.ny + b[:, 1]
        self.order = np.argsort(key, kind="stable"); u, s = np.unique(key[self.order], return_index=True); self.key = u; self.s = np.r_[s, len(P)]; self.size = size
        self.corner = (np.c_[u // self.ny, u % self.ny] + self.lo) * size

    def near(self, c, r):
        """Slices of self.order whose square comes within r of the point c in plan."""
        d = np.maximum(np.maximum(self.corner - c[:2], c[:2] - self.corner - self.size), 0)
        return [slice(self.s[i], self.s[i + 1]) for i in np.nonzero(np.hypot(*d.T) <= r)[0]]


def load_survey():
    """Survey points (float32, as stored) and colours, sorted by 10 m square."""
    a = read_pcd(SP.tls_path("kb04")); n = len(a); P = np.empty((n, 3), np.float32); C = np.empty((n, 3), np.uint8)
    for s in range(0, n, 4_000_000):
        q = np.asarray(a[s:s + 4_000_000]); u = q["rgb"].astype(np.float32).view(np.uint32)
        for j, f in enumerate("xyz"):
            P[s:s + len(q), j] = q[f]
        for j, sh in enumerate((16, 8, 0)):
            C[s:s + len(q), j] = (u >> sh) & 255
    B = Blocks(P); P = P[B.order]; C = C[B.order]; B.order = None; return P, C, B


def survey_image(cam, Tc, P, B):
    """The survey's closed depth image in one camera."""
    d0 = np.full(CO.FINE ** 2 * cam.w * cam.h, np.inf, np.float32); r0 = np.zeros(len(d0), np.float32); w = CO.FINE * cam.w; c = np.linalg.inv(Tc)[:3, 3]
    for sl in B.near(c, CO.DMAX):
        q = P[sl].astype(np.float64) @ Tc[:3, :3].T + Tc[:3, 3]; q = q[(q[:, 2] > 0.2) & (np.einsum("ij,ij->i", q, q) <= CO.DMAX ** 2)]
        if not len(q):
            continue
        ok, uv = CO.visible(cam, q, False); q = q[ok]; d = np.linalg.norm(q, axis=1); px = CO.fine_pixels(uv); k = px[:, 1] * w + px[:, 0]
        o = np.nonzero(d < d0[k])[0]; o = o[np.argsort(-d[o], kind="stable")]; d0[k[o]] = d[o]; r0[k[o]] = CO.pixel_radius(cam, q[o], 0.02)
    f = np.nonzero(np.isfinite(d0))[0]; return CO.closed_image(cam, np.c_[f % w, f // w], d0[f], r0[f])


def jobs_of(z, ts, t0, t1):
    out = []
    for c in range(3):
        nm = sorted(n for n in z.namelist() if n.startswith(f"cam{c}/") and n.endswith(".jpg")); ti = np.array([float(Path(n).stem) for n in nm])
        for s in np.arange(np.ceil(t0), t1, 1.0):
            i = int(np.argmin(np.abs(ti - s)))
            if abs(ti[i] - s) < 0.05:
                out.append((c, nm[i], float(ti[i])))
    return sorted(out, key=lambda j: j[2])


def medians(C, n):
    out = np.zeros((len(C), 3), np.float32); m = np.minimum(n, CO.K)
    for k in range(1, CO.K + 1):
        s = np.nonzero(m == k)[0]
        for a in range(0, len(s), 500_000):
            out[s[a:a + 500_000]] = np.median(C[s[a:a + 500_000], :k], axis=1)
    return out


def nearest_survey(M, BM, P, B, reach=0.03):
    """Index of the survey point nearest to each map point, -1 beyond reach; square by square to keep memory small."""
    j = np.full(len(M), -1, np.int64)
    for i in range(len(BM.key)):
        q = BM.order[BM.s[i]:BM.s[i + 1]]; lo, hi = M[q].min(0) - 0.05, M[q].max(0) + 0.05; idx = []
        for sl in B.near(BM.corner[i] + BM.size / 2, BM.size):
            p = P[sl]; idx.append(sl.start + np.nonzero(np.all((p >= lo) & (p <= hi), 1))[0])
        idx = np.concatenate(idx) if idx else np.zeros(0, np.int64)
        if len(idx):
            d, k = cKDTree(P[idx].astype(np.float64)).query(M[q], distance_upper_bound=reach, workers=THREADS); f = np.isfinite(d); j[q[f]] = idx[k[f]]
    return j


def real(smoke, say, out):
    ref = json.loads((Path(__file__).resolve().parents[2] / f"results/ch37/colour/{'smoke' if smoke else 'full'}/colour.json").read_text())
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); t0, t1 = (ts[0] + 100, ts[0] + 160) if smoke else (ts[0] + 1, ts[-1] - 1)
    M = CO.build_map(SP.Sweeps("kb04"), ts, T, t0, t1); N = len(M); BM = Blocks(M); cams = CO.cameras(); say("map", N); NM = normals(M); say("normals")
    z = zipfile.ZipFile(SP.seq_dir("kb04") / "raw/images.zip"); jobs = jobs_of(z, ts, t0, t1); K = CO.K; CO._jit(); from PIL import Image
    pose = lambda c, t: SP.T_CAM_LIDAR[c] @ np.linalg.inv(SP.T_BASE_LIDAR) @ np.linalg.inv(SP.interp(ts, T, [t])[0])

    def reach_of(Tc):
        return np.sort(np.concatenate([BM.order[s] for s in BM.near(np.linalg.inv(Tc)[:3, 3], CO.DMAX)]))

    def view(job):
        c, name, ti = job; Tc = pose(c, ti); idx = reach_of(Tc); Pc = M[idx] @ Tc[:3, :3].T + Tc[:3, 3]
        im = np.asarray(Image.open(io.BytesIO(z.read(name))).convert("RGB")); i0, uv0 = CO.visible(cams[c], Pc, False)
        col = im[np.round(uv0[:, 1]).astype(int), np.round(uv0[:, 0]).astype(int)]; m = {}
        nc = NM[idx] @ Tc[:3, :3].T
        for r in TESTS:
            m[r] = kept(cams[c], Pc, r, nc)[i0]
        return ti, idx[i0].astype(np.int32), col, m

    # colours, image numbers and count of the first K views of every point, for each rule
    C = {r: np.zeros((N, K, 3), np.uint8) for r in RULES}; Tm = {r: np.full((N, K), -1, np.int16) for r in RULES}; when = np.array([j[2] for j in jobs] + [np.nan]); cnt = {r: np.zeros(N, np.int32) for r in RULES}
    leak = np.zeros((N, K), bool); views = {r: 0 for r in RULES}; cross = dict(cell_only=0, closed_only=0)
    part = out / "views_part.npz"; start = 0                # the view stage is saved every 200 images and taken up again from there

    def save(done):
        with open(out / "views_part.tmp", "wb") as fh:
            np.savez(fh, done=done, N=N, leak=leak, views=json.dumps([views, cross]), **{f"C_{r}": C[r] for r in RULES}, **{f"T_{r}": Tm[r] for r in RULES}, **{f"n_{r}": cnt[r] for r in RULES})
        os.replace(out / "views_part.tmp", part)

    if part.exists():
        with np.load(part) as f:
            if int(f["N"]) == N:
                start = int(f["done"]); leak = f["leak"]; views, cross = json.loads(str(f["views"])); C = {r: f[f"C_{r}"] for r in RULES}; Tm = {r: f[f"T_{r}"] for r in RULES}; cnt = {r: f[f"n_{r}"] for r in RULES}; say("taken up at image", start)
    with ThreadPoolExecutor(THREADS) as pool:
        for s in range(start, len(jobs), 2 * THREADS):
            for nr, (ti, idx, col, m) in enumerate(pool.map(view, jobs[s:s + 2 * THREADS]), s):
                m["none"] = np.ones(len(idx), bool); cross["cell_only"] += int((m["cell"] & ~m["closed"]).sum()); cross["closed_only"] += int((m["closed"] & ~m["cell"]).sum())
                for r in RULES:
                    k = np.nonzero(m[r])[0]; views[r] += len(k); k = k[cnt[r][idx[k]] < K]; i = idx[k]; n = cnt[r][i]
                    C[r][i, n] = col[k]; Tm[r][i, n] = nr; cnt[r][i] = n + 1
                    if r == "cell":
                        leak[i, n] = ~m["closed"][k]
            if s // (2 * THREADS) % 25 == 0:
                say("images", min(len(jobs), s + 2 * THREADS), "of", len(jobs)); save(s + 2 * THREADS) if s > start else None
    if start < len(jobs):
        save(len(jobs))
    say("views", views, cross)
    rng = np.random.default_rng(373); blk = CO.blocks(M); med = {r: medians(C[r], cnt[r]) for r in RULES}; got = {r: cnt[r] > 0 for r in RULES}; res = dict(smoke=smoke, map_points=N, images=len(jobs), views=views, views_cross=cross, settings={})
    dv = {}; gap = {}; note = lambda: (out / "partial.json").write_text(json.dumps(res, indent=1))
    for r in RULES:
        t = when[Tm[r]]; dt = np.abs(t - t[:, :1]); far = np.argmax(np.where(np.isfinite(dt), dt, -1.0), axis=1); far_dt = np.abs(t[np.arange(N), far] - t[:, 0]); i = np.nonzero((cnt[r] >= 2) & (np.nan_to_num(far_dt) >= 2.0))[0]; del t, dt
        d = np.full(N, np.nan, np.float32); d[i] = np.abs(C[r][i, 0].astype(np.float32) - C[r][i, far[i]].astype(np.float32)).mean(1); dv[r] = d; gap[r] = far_dt.astype(np.float32)
        res["settings"][r] = dict(coloured=int(got[r].sum()), views_mean=float(np.minimum(cnt[r], K)[got[r]].mean()), pairs=len(i), view_diff_median=float(np.median(d[i])),
                                  view_diff_p90=float(np.percentile(d[i], 90)), pair_dt_median_s=float(np.median(far_dt[i])))
    say("settings", res["settings"])
    stored = np.minimum(cnt["cell"], K); nl = leak.sum(1); both = got["cell"] & got["closed"]; ch = np.abs(med["closed"] - med["cell"]).mean(1)
    res["B1"] = dict(stored_views=int(stored.sum()), stored_views_called_hidden=int(nl.sum()), share=float(nl.sum() / stored.sum()), points_with_one=float((nl[got["cell"]] > 0).mean()),
                     points_with_half=float((nl[got["cell"]] * 2 >= stored[got["cell"]]).mean()), lost=int((got["cell"] & ~got["closed"]).sum()), gained=int((~got["cell"] & got["closed"]).sum()),
                     coloured_in_both=int(both.sum()), changed=float((ch[both] > 0).mean()), changed_over_10=float((ch[both] > 10).mean()), changed_over_30=float((ch[both] > 30).mean()))
    say("B1", res["B1"]); note(); del C, Tm, leak
    P, SC, B = load_survey(); say("survey", len(P)); j = nearest_survey(M, BM, P, B); say("nearest survey points", int((j >= 0).sum()))
    a = np.nonzero(got["none"] & got["cell"] & (j >= 0))[0]; sc = SC[j[a]].astype(float); gain = [np.polyfit(med["cell"][a, c].astype(float), sc[:, c], 1) for c in range(3)]
    rs = {r: np.abs(np.stack([np.polyval(gain[c], med[r][a, c].astype(float)) for c in range(3)], 1) - sc).mean(1) for r in RULES}
    w = lambda v: dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)))
    res["survey_as_published"] = dict(points=len(a), none=w(rs["none"]), cell=w(rs["cell"]))
    k = got["closed"][a]; b = blk[a][k]; q = {r: rs[r][k] for r in RULES}; chg = ch[a][k] > 10
    res["B2"] = dict(points=int(k.sum()), **{r: w(q[r]) for r in RULES}, **{f"closed_minus_cell_p{p}": CO.boot_diff(q["closed"], q["cell"], b, rng, p) for p in (50, 90)},
                     **{f"closed_minus_none_p{p}": CO.boot_diff(q["closed"], q["none"], b, rng, p) for p in (50, 90)},
                     changed_over_10=dict(points=int(chg.sum()), **{r: w(q[r][chg]) for r in RULES}))
    g2 = [np.polyfit(med["closed"][a[k], c].astype(float), sc[k][:, c], 1) for c in range(3)]
    res["B2"]["closed_with_its_own_gain"] = w(np.abs(np.stack([np.polyval(g2[c], med["closed"][a[k], c].astype(float)) for c in range(3)], 1) - sc[k]).mean(1)); say("B2", res["B2"])
    y = ~np.isnan(dv["cell"]) & ~np.isnan(dv["closed"]); res["views_agree"] = dict(points=int(y.sum()), **{f"closed_minus_cell_p{p}": CO.boot_diff(dv["closed"][y], dv["cell"][y], blk[y], rng, p) for p in (50, 90)})
    say("views agree", res["views_agree"]); R, F = ref["settings"], ref["survey"]; mine = res["settings"]; S_ = res["survey_as_published"]
    dif = [abs(mine[m][f] - R[t][f]) for m, t in (("none", "without_test"), ("cell", "with_test")) for f in ("view_diff_median", "view_diff_p90")] + [abs(S_[m][f] - F[t][f]) for m, t in (("none", "without_test"), ("cell", "with_test")) for f in ("median", "p90")]
    cn = [abs(N - ref["map_points"]), abs(len(jobs) - ref["images"]), abs(mine["none"]["coloured"] - R["without_test"]["coloured"]), abs(mine["cell"]["coloured"] - R["with_test"]["coloured"]), abs(len(a) - F["points"]),
          abs(views["cell"] - ref["C4"]["views_with_test"]), abs(views["none"] - ref["C4"]["views_without"])]
    res["B0"] = dict(max_level_difference=float(max(dif)), count_differences=cn, PASS=bool(max(dif) <= 0.01 and max(cn[:5]) <= 10)); say("B0", res["B0"]); note(); rg = np.random.default_rng(374)

    pt = [("cell", "none"), ("slope", "none"), ("slope", "cell"), ("closed", "none"), ("closed", "cell")]; all_ = np.logical_and.reduce([got[r] for r in RULES])[a]; u = a[all_]; bu = blk[u]; s2 = sc[all_]; half = np.random.default_rng(375).permutation(blk.max() + 1)[bu] % 2 == 0; own = {}
    for r in RULES:
        v = med[r][u].astype(float); o = np.empty(len(u))
        for h in (half, ~half):
            o[h] = np.abs(np.stack([np.polyval(np.polyfit(v[~h, c], s2[~h, c], 1), v[h, c]) for c in range(3)], 1) - s2[h]).mean(1)
        own[r] = o
    res["C2"] = dict(points=len(u), **{r: w(own[r]) for r in RULES}, **{f"{x}_minus_{y_}_p{p}": CO.boot_diff(own[x], own[y_], bu, rg, p) for x, y_ in pt for p in (50, 90)})
    res["C2"]["claim_stands"] = any(res["C2"][f"cell_minus_none_p{p}"][0] < -3 * res["C2"][f"cell_minus_none_p{p}"][1] for p in (50, 90)); say("C2", res["C2"]); res["C3"] = {}
    for x, y_ in pt:
        k = ~np.isnan(dv[x]) & ~np.isnan(dv[y_]) & (np.abs(np.nan_to_num(gap[x]) - np.nan_to_num(gap[y_])) <= 0.5); res["C3"][f"{x}_minus_{y_}"] = dict(points=int(k.sum()), median_gap_s=float(np.median(gap[x][k])), **{f"p{p}": CO.boot_diff(dv[x][k], dv[y_][k], blk[k], rg, p) for p in (50, 90)})
    e_, s_ = res["C3"]["cell_minus_none"]["p50"]; res["C3"]["gap_explains"] = bool(abs(e_) <= 3 * s_); say("C3", res["C3"]); note()
    del med, SC, rs, q, own, dv, gap

    def judge(job):
        c, _, ti = job; Tc = pose(c, ti); cam = cams[c]; at = reach_of(Tc); Pc = M[at] @ Tc[:3, :3].T + Tc[:3, 3]; i0, uv = CO.visible(cam, Pc, False); Pc = Pc[i0]; nc = NM[at[i0]] @ Tc[:3, :3].T; d = np.linalg.norm(Pc, axis=1)
        im = survey_image(cam, Tc, P, B); px = CO.fine_pixels(uv)
        hid = CO.hidden(im, px, d - np.maximum(0.5, 0.05 * d)); vis = ~CO.hidden(im, px, d - np.maximum(CO.TOL, CO.TOL_REL * d)); o = dict(projecting=len(d), hidden=int(hid.sum()), seen=int(vis.sum()))
        front = im[0][px[:, 1], px[:, 0]] < 8.7; K_ = {r: kept(cam, Pc, r, nc) for r in TESTS}; o["hidden_near"] = int((hid & front).sum())
        o["hidden_kept_by_both"] = int((hid & K_["cell"] & K_["closed"]).sum()); o["seen_removed_by_both"] = int((vis & ~K_["cell"] & ~K_["closed"]).sum())
        for r in TESTS:
            k = K_[r]; o[r + "_hidden_near_kept"] = int((k & hid & front).sum()); o[r + "_hidden_kept"] = int((k & hid).sum()); o[r + "_seen_removed"] = int((~k & vis).sum()); o[r + "_kept"] = int(k.sum())
        with open(out / "judged.jsonl", "a") as fh:
            fh.write(json.dumps(dict(image=job[1], **o)) + "\n")
        return o

    pick = jobs[::5 if smoke else 20]
    with ThreadPoolExecutor(2) as pool:
        o = list(pool.map(judge, pick))
    s = {k: int(sum(v[k] for v in o)) for k in o[0]}; e = {}
    for r in TESTS:                                     # shares, with a bootstrap over the images
        rng = rg if r == "slope" else rng
        f = lambda ix: (100 * sum(o[i][r + "_hidden_kept"] for i in ix) / sum(o[i]["hidden"] for i in ix), 100 * sum(o[i][r + "_seen_removed"] for i in ix) / sum(o[i]["seen"] for i in ix),
                        100 * sum(o[i][r + "_hidden_kept"] for i in ix) / sum(o[i][r + "_kept"] for i in ix))
        bs = np.array([f(rng.integers(0, len(o), len(o))) for _ in range(500)]); e[r] = {n: [float(f(range(len(o)))[m]), float(bs[:, m].std())] for m, n in enumerate(("hidden_kept_pct", "seen_removed_pct", "kept_that_are_hidden_pct"))}
    res["B3"] = dict(images=len(pick), counts=s, shares=e, better=bool(2 * s["closed_hidden_kept"] <= s["cell_hidden_kept"] and s["closed_seen_removed"] <= s["cell_seen_removed"]),
                     better_slope=bool(2 * s["slope_hidden_kept"] <= s["cell_hidden_kept"] and s["slope_seen_removed"] <= s["cell_seen_removed"])); say("B3", res["B3"]); return res


if __name__ == "__main__":
    out = Path(sys.argv[1]); mode = next(m for m in ("known", "causes", "smoke", "full") if f"--{m}" in sys.argv); out = out / mode; out.mkdir(parents=True, exist_ok=True); t = time.time()
    say = lambda *a: print(f"[{time.time() - t:5.0f} s]", *a, flush=True); seq = SP.seq_dir("kb04")
    inputs = [SP.ROOT / f"calibration/cam{c}.yaml" for c in range(3)] + ([] if mode == "causes" else [seq / "processed/trajectory/gt-tum.txt"]) + ([] if mode in ("known", "causes") else [SP.tls_path("kb04")])
    with RunRecord(out, dict(mode=mode, vox=V, rho=float(RHO), cell=CO.CELL, tol=[CO.TOL, CO.TOL_REL]), inputs):
        if mode == "known":
            res = known(); res["A4"] = handson_image(); say("A4", res["A4"])
        elif mode == "causes":
            res = causes()
        else:
            res = real(mode == "smoke", say, out)
        res["seconds"] = time.time() - t; (out / "diag_cell.json").write_text(json.dumps(res, indent=1))
