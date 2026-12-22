"""Figure 1.2: one section of a Keble façade (a doorway with steps) as four representations of the same LiDAR returns.

    SPIRES_ROOT=<dataset root> python -m labs.ch01.facade RUN_DIR [--smoke]

Frame: a = along the façade, b = out of the façade towards the quadrangle, h = height. Origin at the doorway, h = 0 at
Z0. Box a in [-4, 4] m, b in [-1.5, 4] m, h in [0, 8.5] m.
Rays: every de-skewed, de-duplicated return of the sequence whose segment from sensor to point meets the box.
Representations (minimal versions, Chapters 15-18 build the full ones):
  points     returns whose end point lies in the box.
  occupancy  10 cm cells, log-odds +0.85 for the cell holding a return, -0.4 for each cell a ray crosses before it
             (one update per ray and cell, no clamping), drawn where the log-odds is > 0.
  tsdf       5 cm voxels, projective distance rho - t sampled every 2.5 cm for |rho - t| <= tau = 15 cm, plain average.
  mesh       zero level set of the TSDF by marching cubes (scikit-image), only where the TSDF was observed.

SMOKE (--smoke: every 10th sweep, 800 x 500 px renders, 16 samples), written before running:
 History: first smoke run failed F0 (175 mm) and F1 (8.2 cm). Cause test: synthetic vertex offsets were bimodal, ~10k
 within 2.5 cm of the plane and ~15k at 15-27 cm behind it, a false surface where the -tau edge of the band meets the
 +tau fill of unobserved voxels. The TSDF itself changes sign once (per-slab test). A cube mask passed to scikit-image
 did not remove the false surface (149 mm), so mesh_from now keeps only faces whose vertices lie between two observed
 voxels. Criteria unchanged.
 F0 known answer (analytic): synthetic rays from origins 2-8 m in front of the plane b = 0, ending on it with 2 cm range
    noise, fused by the same tsdf(): median |b| of the mesh vertices <= 5 mm, and the TSDF one voxel in front of the
    plane is positive.
 F1 real data, against the full 1 cm survey: median distance of the mesh vertices <= median distance of the single
    returns in the same box (fusion must not be worse than its inputs, Section 1.6).
    Ruling 2026-12-15 (owner). The first form, mesh median <= 2.11 cm (site-wide pooled per-return median of S3, measured
    on the 4 cm thinned survey), failed at 3.02 cm. Cause tests: the 4 cm thinning alone adds ~0.5 cm (2.55 cm against
    the full survey), and the single returns in this box measure 2.60 cm against the full survey, so the site-wide value
    does not fit this section. The 4 cm numbers are still reported.
 F2 bookkeeping: TSDF weight sum = number of samples that fell inside the grid.
 F3 camera check as in fig_data (marker at the doorway origin, 3 px).
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

C0 = np.array([93.47, 73.99]); Z0 = 7.0                                # doorway position in the figure frame (site_tls.npz)
N_OUT = np.array([-0.418, 0.908]); N_OUT /= np.linalg.norm(N_OUT)      # façade normal towards the quadrangle
E_ALONG = np.array([N_OUT[1], -N_OUT[0]])
LO, HI = np.array([-4.0, -1.5, 0.0]), np.array([4.0, 4.0, 8.5])
V, TAU, VO = 0.05, 0.15, 0.10


def to_frame(x, off):
    """Absolute world -> façade frame (a, b, h). off: the figure offset (site frame = world - off)."""
    q = x[:, :2] - off[:2] - C0
    return np.c_[q @ E_ALONG, q @ N_OUT, x[:, 2] - off[2] - Z0]


def segment_box(o, p, lo, hi):
    """Entry and exit parameters (0..1 along o->p) of each segment through the box (t0 > t1: no intersection)."""
    d = p - o
    with np.errstate(divide="ignore", invalid="ignore"):
        ta, tb = (lo - o) / d, (hi - o) / d
    t0 = np.nanmax(np.minimum(ta, tb), 1).clip(0, 1); t1 = np.nanmin(np.maximum(ta, tb), 1).clip(0, 1)
    return t0, t1


def gather(args):
    i0, i1, step, off = args
    from recon3d import spires as S
    sw = S.Sweeps("kb04"); ts, T = S.tum(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    O, P = [], []
    for i in range(i0, i1, step):
        a = sw[i]; d = S.deskew(a[~S.dual_duplicate_mask(a)], ts, T)
        if not len(d["p"]): continue
        o, p = to_frame(d["o"], off), to_frame(d["p"], off)
        t0, t1 = segment_box(o, p, LO - TAU, HI + TAU); m = t0 < t1
        O.append(o[m].astype(np.float32)); P.append(p[m].astype(np.float32))
    return (np.concatenate(O), np.concatenate(P)) if O else None


def grid_index(x, v, lo, shape):
    k = np.floor((x - lo) / v).astype(np.int64); ok = np.all((k >= 0) & (k < shape), 1)
    return np.ravel_multi_index(k[ok].T, shape), ok


def tsdf(o, p, lo=LO, hi=HI, v=V, tau=TAU, chunk=200_000):
    shape = tuple(np.ceil((hi - lo) / v).astype(int)); S_ = np.zeros(np.prod(shape)); W = np.zeros(np.prod(shape)); n_in = 0
    ks = np.arange(-tau, tau + 1e-9, v / 2)
    for c in range(0, len(p), chunk):
        oo, pp = o[c:c + chunk].astype(np.float64), p[c:c + chunk].astype(np.float64)
        u = pp - oo; u /= np.linalg.norm(u, axis=1, keepdims=True)
        x = (pp[:, None, :] + u[:, None, :] * ks[None, :, None]).reshape(-1, 3); sd = np.tile(-ks, len(pp))
        idx, ok = grid_index(x, v, lo, shape); n_in += int(ok.sum())
        S_ += np.bincount(idx, sd[ok], len(S_)); W += np.bincount(idx, minlength=len(W))
    D = np.where(W > 0, S_ / np.maximum(W, 1), tau).reshape(shape)
    return D, W.reshape(shape), n_in


def occupancy(o, p, lo=LO, hi=HI, v=VO, chunk=50_000):
    shape = tuple(np.ceil((hi - lo) / v).astype(int)); L = np.zeros(np.prod(shape))
    hi_idx, ok = grid_index(p.astype(np.float64), v, lo, shape); L += 0.85 * np.bincount(hi_idx, minlength=len(L))
    t0, t1 = segment_box(o.astype(np.float64), p.astype(np.float64), lo, hi)
    rho = np.linalg.norm(p - o, axis=1).astype(np.float64); t1 = np.minimum(t1, 1 - v / np.maximum(rho, v))
    sel = np.nonzero(t0 < t1)[0]
    for c in range(0, len(sel), chunk):
        j = sel[c:c + chunk]; oo, pp = o[j].astype(np.float64), p[j].astype(np.float64)
        n = np.maximum(np.ceil((t1[j] - t0[j]) * rho[j] / (v / 2)).astype(int), 1)
        ray = np.repeat(np.arange(len(j)), n); k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        t = t0[j][ray] + (t1[j] - t0[j])[ray] * (k + 0.5) / n[ray]
        x = oo[ray] + (pp - oo)[ray] * t[:, None]
        idx, okx = grid_index(x, v, lo, shape)
        pair = np.unique(ray[okx] * len(L) + idx)              # one free update per ray and cell
        L += -0.4 * np.bincount(pair % len(L), minlength=len(L))
    return L.reshape(shape)


def mesh_from(D, W, lo=LO, v=V, allow_degenerate=True):
    from skimage.measure import marching_cubes
    # tsdf() samples each ray at its end point, so a voxel that holds only that sample has the value 0: every edge that
    # meets it gets a vertex at the voxel's centre, and the triangles between those vertices have no area. They do not
    # change the surface; allow_degenerate=False leaves them out.
    # Each vertex lies on the edge between two voxel centres. Keep a face only if all its vertices lie on edges between
    # two observed voxels: an unobserved voxel (filled with +tau) next to the -tau edge of the band behind a surface
    # would otherwise add a false surface tau + v/2 behind the real one. (scikit-image's mask= did not remove it.)
    vs, fs, _, _ = marching_cubes(D, level=0.0, allow_degenerate=allow_degenerate)
    vs = vs.astype(np.float64) * v               # scaled here: with a spacing, allow_degenerate=False returns float32, too coarse for the test below
    o = W > 0; k = vs / v; hi_ = np.array(o.shape) - 1
    k0 = np.clip(np.floor(k + 1e-6).astype(int), 0, hi_); k1 = np.clip(np.ceil(k - 1e-6).astype(int), 0, hi_)
    good = o[tuple(k0.T)] & o[tuple(k1.T)]; fs = fs[good[fs].all(1)]
    used = np.unique(fs); remap = np.full(len(vs), -1); remap[used] = np.arange(len(used)); vs, fs = vs[used], remap[fs]
    return (vs + lo + v / 2).astype(np.float32), fs.astype(np.int32)


def synthetic_check(seed=0):
    rng = np.random.default_rng(seed); n = 200_000
    hit = np.c_[rng.uniform(-3, 3, n), np.zeros(n), rng.uniform(1, 7, n)]
    org = np.c_[rng.uniform(-3, 3, n), rng.uniform(2, 8, n), rng.uniform(1, 3, n)]
    u = hit - org; r = np.linalg.norm(u, axis=1); u /= r[:, None]
    p = org + u * (r + rng.normal(0, 0.02, n))[:, None]
    D, W, _ = tsdf(org, p); vs, _ = mesh_from(D, W)
    inner = np.all((vs[:, [0, 2]] > [-2.5, 1.5]) & (vs[:, [0, 2]] < [2.5, 6.5]), 1)
    k = np.floor((np.array([0.0, V, 4.0]) - LO) / V).astype(int)
    return dict(median_abs_b_mm=float(np.median(np.abs(vs[inner, 1])) * 1000), front_value=float(D[tuple(k)]), n_vertices=int(inner.sum()))


def slice_png(D, W, h, out, up=8):
    """Horizontal TSDF slice at height h: diverging blue (+, in front) / red (-, behind), light grey midpoint, zero
    contour in ink. Voxels never observed are a flat pale grey (228), darker than the midpoint (239) and unsaturated."""
    from PIL import Image, ImageDraw
    from skimage.measure import find_contours
    k = int((h - LO[2]) / V); s = (D[:, :, k] / TAU).clip(-1, 1); obs = W[:, :, k] > 0
    pos, neg, mid = np.array([35, 112, 205.]), np.array([236, 70, 71.]), np.array([239, 239, 239.])
    f = np.abs(s)[..., None]; col = np.where(s[..., None] >= 0, mid * (1 - f) + pos * f, mid * (1 - f) + neg * f)
    img = np.zeros(s.shape + (4,), np.uint8); img[..., :3] = np.where(obs[..., None], col.round(), 228); img[..., 3] = 255   # pale grey = not observed
    img = np.kron(img.transpose(1, 0, 2)[::-1], np.ones((up, up, 1), np.uint8))       # rows = b (far side on top), cols = a
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    for cnt in find_contours(s.T[::-1], 0.0, mask=obs.T[::-1]):
        dr.line([(x * up + up / 2, y * up + up / 2) for y, x in cnt], fill=(27, 26, 24, 255), width=3)
    im.save(out)


def main(run, smoke):
    from scipy.spatial import cKDTree
    import subprocess
    from labs.ch01.fig_data import blender, camera_check
    fig = run / "fig"; fig.mkdir(exist_ok=True); off = np.load(run / "tls.npz")["offset"]; tag = "_smoke" if smoke else ""
    res = {"F0": synthetic_check()}
    res["F0"]["PASS"] = bool(res["F0"]["median_abs_b_mm"] <= 5.0 and res["F0"]["front_value"] > 0)
    from recon3d import spires as S
    n = len(S.Sweeps("kb04")); step = 10 if smoke else 1
    chunks = [(int(a), int(min(a + 170, n)), step, off) for a in range(0, n, 170)]
    with Pool(20) as pool:
        parts = [r for r in pool.map(gather, chunks) if r is not None]
    o = np.concatenate([q[0] for q in parts]); p = np.concatenate([q[1] for q in parts])
    inbox = np.all((p >= LO) & (p <= HI), 1)
    D, W, n_in = tsdf(o[inbox], p[inbox]); vs, fs = mesh_from(D, W)
    res["F2"] = dict(weight_sum=float(W.sum()), samples_in_grid=n_in, PASS=bool(W.sum() == n_in))
    occ = occupancy(o, p)
    from labs.ch01.build_data import load_tls
    med = lambda e: float(np.median(e[np.isfinite(e)]) * 100)
    q = lambda T, X: cKDTree(T).query(X, distance_upper_bound=0.5, workers=-1)[0]
    cn = np.array([[a, b, h] for a in (LO[0] - 1, HI[0] + 1) for b in (LO[1] - 1, HI[1] + 1) for h in (LO[2] - 1, HI[2] + 1)])
    wc = np.c_[C0[0] + cn[:, 0] * E_ALONG[0] + cn[:, 1] * N_OUT[0], C0[1] + cn[:, 0] * E_ALONG[1] + cn[:, 1] * N_OUT[1], cn[:, 2] + Z0] + off
    tf = to_frame(load_tls(wc.min(0), wc.max(0))[0], off); tf = tf[np.all((tf >= LO - 1) & (tf <= HI + 1), 1)]
    t = np.load(run / "tls.npz"); t4 = to_frame(t["xyz"].astype(np.float64) + off, off); t4 = t4[np.all((t4 >= LO - 1) & (t4 <= HI + 1), 1)]
    e_mesh, e_pts = q(tf, vs), q(tf, p[inbox])
    res["F1"] = dict(mesh_median_cm=med(e_mesh), returns_median_cm=med(e_pts), mesh_share_beyond_50cm=float((~np.isfinite(e_mesh)).mean()),
                     survey_points=int(len(tf)), thinned4cm_mesh_median_cm=med(q(t4, vs)), thinned4cm_returns_median_cm=med(q(t4, p[inbox])))
    res["F1"]["PASS"] = bool(res["F1"]["mesh_median_cm"] <= res["F1"]["returns_median_cm"])
    res["counts"] = dict(rays=int(len(o)), returns_in_box=int(inbox.sum()), occupied_cells=int((occ > 0).sum()), tsdf_observed=int((W > 0).sum()),
                         mesh_vertices=int(len(vs)), mesh_faces=int(len(fs)), sweeps_used=len(range(0, n, step)))
    # figure inputs (figure frame = façade frame)
    k = np.argwhere(occ > 0); cells = (LO + (k + 0.5) * VO).astype(np.float32)
    pts = p[inbox]; pts = pts[np.random.default_rng(0).permutation(len(pts))[:4_000_000]]
    np.savez(fig / "facade_points.npz", xyz=pts); np.savez(fig / "facade_occ.npz", xyz=cells)
    np.savez(fig / "facade_mesh.npz", verts=vs, faces=fs)
    hs = 3.0; slice_png(D, W, hs, fig / f"facade_slice{tag}.png")
    corners = [[LO[0], HI[1], hs], [HI[0], HI[1], hs], [HI[0], LO[1], hs], [LO[0], LO[1], hs]]   # image (0,0)=top-left
    corners = [corners[3], corners[2], corners[1], corners[0]]                                    # uv (0,0) = bottom-left
    cam = dict(loc=[7.5, 16.5, 7.0], target=[0.0, 1.0, 4.4], lens=40.0)
    W_, H_ = (800, 500) if smoke else (1600, 1000)
    base = dict(res=[W_, H_], samples=16 if smoke else 256, camera=cam, transparent=True, view="AgX",
                world={"color": [1, 1, 1], "strength": 0.9}, sun=dict(elev=38, az=150, strength=2.4, color=[1, 0.97, 0.93], angle=3))
    clay = [0.72, 0.70, 0.66]
    specs = {"points": [dict(points=str(fig / "facade_points.npz"), radius=0.012, color=clay)],
             "occ": [dict(points=str(fig / "facade_occ.npz"), cube=VO, radius=0.05, color=clay)],
             "tsdf": [dict(points=str(fig / "facade_points.npz"), radius=0.006, color=[0.80, 0.78, 0.75]),
                      dict(plane=str(fig / f"facade_slice{tag}.png"), corners=corners, strength=1.0)],
             "mesh": [dict(mesh=str(fig / "facade_mesh.npz"), color=clay)]}
    for name, layers in specs.items():
        sp = dict(base, out=str(fig / f"facade_{name}{tag}.png"), layers=layers)
        if name == "tsdf": sp["view"] = "Standard"            # the slice colours are data: show them unchanged
        (fig / f"facade_{name}{tag}.json").write_text(json.dumps(sp)); blender(fig / f"facade_{name}{tag}.json")
    if smoke:
        res["F3"] = camera_check(fig, base, np.zeros(3), cam, W_, H_, "facade"); res["F3"]["PASS"] = res["F3"]["error_px"] <= 3.0
    res["slice_h"] = hs; res["camera"] = cam
    res["PASS"] = all(res[k]["PASS"] for k in ("F0", "F1", "F2", "F3") if k in res)
    (fig / f"facade{tag}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--smoke" in sys.argv)
