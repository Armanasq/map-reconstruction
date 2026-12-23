"""Figure inputs for Chapter 1, from a build_data run.

    python -m labs.ch01.fig_data RUN_DIR {site|sweep} [--smoke]

site   Figure 1.1: survey (true colour) and fused map cropped to the walked area plus a margin, the walked path, and one
       camera shared by both panels. Writes RUN_DIR/fig/site_*.npz and site_{tls,fused}.json (Blender scene specs).

sweep  Figure 1.5: the sweep whose rotation over its 0.1 s is closest to the 95th percentile of the sequence, placed with
       one pose (the sweep's median time) and with per-point poses, coloured by distance to the survey (0-20 cm), and the
       median distance per range band, pooled over the 20 sweeps of build_data's S3, for both placements.

SMOKE (sweep, --smoke renders at 800 x 500, 16 samples, the data part is the same as the full run), written before running:
 W1 the pooled 2-10 m median over the S3 sweeps reproduces stats.json S3_median_deskew_m and S3_median_noskew_m within
    1e-9 m (bookkeeping: same sweeps, same survey query).
 W2 known answer from the poses alone (triangle inequality): a return at range rho, placed with the sensor pose
    (R_j, t_j) at its own time instead of (R_m, t_m) at the median time, moves by at most |t_j - t_m| + theta_j rho,
    theta_j the angle of R_m^T R_j. Pass: >= 99 % of returns move by no more than that bound + 2 mm.
    Ruling 2026-12-15 (owner). The first form used one constant velocity per sweep (|s| (v + w (rho + 0.124 m)),
    allowance 1.2x) and failed: 93.1 % within. Cause test: the rotation rate inside the chosen sweep is 64 deg/s in the
    first 50 ms and 31 deg/s in the second (20 Hz reference poses), so the sweep-average rate understates the first
    half by 35 %. The constant-velocity share is still reported (cv_share_within).
 W3 camera check as for site, on the sweep camera (marker at the sensor's median-time position).

SMOKE (site, --smoke): survey and fused map subsampled 1/4, 800 x 500 px, 16 samples, both panels rendered and inspected. Camera check:
a 1 m marker sphere at the first pose of the path, rendered alone with the panel's camera on a transparent film, and the
centroid of its opaque pixels must fall within 3 px of the pixel predicted by an independent pinhole projection (camera
basis built here from loc, target and world up, focal length in pixels = lens / 36 mm * width). This checks the camera
conventions every later figure relies on.
History: the first form took the centroid of pixels that changed between the panel with and without the marker. It
passed (0.85 px), then failed (8.6 px) after a lighting change. Cause test: 69 of 72 changed pixels lay on the marker and
3 lay ~330 px away. The same scene rendered twice without a marker changes 2 pixels above the threshold, so the outliers
are sampling noise, not geometry (the magenta-pixel centroid was 1.25 px off). The marker-only render removes that noise.
"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np

BLENDER = os.environ.get("BLENDER", "blender")                      # Blender 4.5 LTS; set BLENDER to its path if not on PATH
RENDER = str(Path(__file__).with_name("render.py"))
DUSK = dict(world={"sky": {"sun_elev": 6.0, "sun_az": 235.0, "strength": 0.6}}, transparent=True,
            sun=dict(elev=14.0, az=235.0, strength=2.4, color=[1.0, 0.78, 0.56], angle=2.0), view="AgX", look="AgX - Medium High Contrast")


def project(p, loc, target, lens, W, H):
    """Pinhole projection, written independently of Blender: returns pixel (x right, y down)."""
    p, loc, target = (np.asarray(v, float) for v in (p, loc, target))
    f = target - loc; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); u = np.cross(r, f)
    q = p - loc; fx = lens / 36.0 * W
    return np.array([W / 2 + fx * q @ r / (q @ f), H / 2 - fx * q @ u / (q @ f)])


def blender(spec):
    r = subprocess.run([BLENDER, "-b", "--factory-startup", "-P", RENDER, "--", str(spec)], capture_output=True, text=True)
    log = [l for l in r.stdout.splitlines() if l.startswith(("RENDER_DEVICE", "LAYER", "WROTE"))]
    print("\n".join(log))
    if r.returncode or not any(l.startswith("WROTE") for l in log):
        print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit("blender failed")


def site(run, smoke):
    fig = run / "fig"; fig.mkdir(exist_ok=True)
    t, a, tr = np.load(run / "tls.npz"), np.load(run / "accum.npz"), np.load(run / "traj.npz")
    off = t["offset"]; assert np.allclose(off, a["offset"])
    path = tr["p"].astype(np.float64) - off
    lo, hi = path.min(0) - 25, path.max(0) + 25
    ground = float(np.median(path[:, 2]) - 1.7)
    def crop(x): return np.all((x[:, :2] >= lo[:2]) & (x[:, :2] <= hi[:2]), 1) & (x[:, 2] < ground + 45)
    tx, trgb = t["xyz"], t["rgb"]; m = crop(tx); tx, trgb = tx[m], trgb[m]
    ax = a["xyz"]; ax = ax[crop(ax)]
    if smoke:
        tx, trgb, ax = tx[::4], trgb[::4], ax[::4]
    np.savez(fig / "site_tls.npz", xyz=tx, rgb=trgb); np.savez(fig / "site_fused.npz", xyz=ax)
    np.savez(fig / "site_path.npz", xyz=(path[::2] + [0, 0, 0.0]).astype(np.float32))
    c = np.r_[(lo[:2] + hi[:2]) / 2, ground]; span = float(np.max(hi[:2] - lo[:2]))
    # look across the long axis of the walked area, so the quadrangles sit square in a landscape frame
    e = np.linalg.eigh(np.cov((path[:, :2] - path[:, :2].mean(0)).T))[1][:, 1]
    az = float(np.arctan2(e[0], e[1])) + np.pi / 2; el = np.radians(52.0); dist = 1.38 * span
    loc = c + dist * np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
    cam = dict(loc=loc.tolist(), target=c.tolist(), lens=50.0)
    W, H = (800, 500) if smoke else (2400, 1500); smp = 16 if smoke else 384
    tag = "_smoke" if smoke else ""
    base = dict(res=[W, H], samples=smp, camera=cam, **DUSK)
    S1 = dict(base, out=str(fig / f"site_tls{tag}.png"), layers=[
        dict(points=str(fig / "site_tls.npz"), radius=0.035, roughness=0.9),
        dict(line=str(fig / "site_path.npz"), radius=0.12, color=[1.0, 0.80, 0.45], strength=3.0)])
    S2 = dict(base, out=str(fig / f"site_fused{tag}.png"), layers=[
        dict(points=str(fig / "site_fused.npz"), radius=0.035, color=[0.60, 0.57, 0.53], roughness=0.9)])
    meta = dict(offset=off.tolist(), crop_lo=lo.tolist(), crop_hi=hi.tolist(), ground=ground, n_tls=int(len(tx)), n_fused=int(len(ax)), camera=cam, res=[W, H])
    (fig / f"site{tag}.json").write_text(json.dumps(meta, indent=1))
    for S, n in ((S1, "tls"), (S2, "fused")):
        (fig / f"site_{n}{tag}.json").write_text(json.dumps(S))
    if smoke:
        p0 = path[0]; S3 = dict(S1, out=str(fig / "site_marker_smoke.png"), layers=[], transparent=True, markers=[dict(xyz=p0.tolist(), radius=1.0, color=[1, 0, 1])])
        (fig / "site_marker_smoke.json").write_text(json.dumps(S3))
        for n in ("tls", "marker"):
            blender(fig / f"site_{n}_smoke.json")
        from PIL import Image
        ch = np.asarray(Image.open(fig / "site_marker_smoke.png"))[..., 3] > 127; yx = np.argwhere(ch)
        got = yx.mean(0)[::-1] if len(yx) else np.array([np.nan, np.nan]); want = project(p0, loc, c, 50.0, W, H)
        err = float(np.linalg.norm(got - want)); ok = bool(err <= 3.0)
        res = dict(marker_pixels=int(ch.sum()), predicted_px=want.tolist(), rendered_px=got.tolist(), error_px=err, PASS=ok)
        (fig / "site_smoke.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
        blender(fig / "site_fused_smoke.json")
    else:
        for n in ("tls", "fused"):
            blender(fig / f"site_{n}.json")
    print(json.dumps(meta, indent=1))


SEQ_BLUE = ["#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
NO_SURVEY = (189, 186, 179)


def ramp(e, vmax=0.20):
    """Sequential blue, light = small distance. Returns uint8 sRGB. Points with no survey point within 2 m are grey."""
    c = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in SEQ_BLUE], float)
    x = np.clip(e / vmax, 0, 1) * (len(c) - 1); i = np.minimum(x.astype(int), len(c) - 2); f = (x - i)[:, None]
    out = c[i] * (1 - f) + c[i + 1] * f; out[~np.isfinite(e)] = NO_SURVEY
    return out.round().astype(np.uint8)


def camera_check(fig, spec, p0, cam, W, H, name):
    S3 = dict(spec, out=str(fig / f"{name}_marker_smoke.png"), layers=[], transparent=True, markers=[dict(xyz=list(map(float, p0)), radius=0.4, color=[1, 0, 1])])
    (fig / f"{name}_marker_smoke.json").write_text(json.dumps(S3)); blender(fig / f"{name}_marker_smoke.json")
    from PIL import Image
    yx = np.argwhere(np.asarray(Image.open(S3["out"]))[..., 3] > 127)
    got = yx.mean(0)[::-1]; want = project(p0, cam["loc"], cam["target"], cam["lens"], W, H)
    return dict(predicted_px=want.tolist(), rendered_px=got.tolist(), error_px=float(np.linalg.norm(got - want)))


def sweep(run, smoke):
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    from recon3d import spires as S
    from labs.ch01.build_data import KEY, load_tls
    fig = run / "fig"; fig.mkdir(exist_ok=True); st = json.loads((run / "stats.json").read_text())
    off = np.load(run / "tls.npz")["offset"]
    ts, T = S.tum(S.seq_dir(KEY) / "processed/trajectory/gt-tum.txt"); sw = S.Sweeps(KEY)
    A, B = S.interp(ts, T, sw.t), S.interp(ts, T, sw.t + 0.1); ok = np.isfinite(A[:, 0, 0]) & np.isfinite(B[:, 0, 0])
    ang = np.full(len(sw), np.nan)
    ang[ok] = np.degrees(np.linalg.norm(Rotation.from_matrix(np.einsum("nji,njk->nik", A[ok, :3, :3], B[ok, :3, :3])).as_rotvec(), axis=1))
    q95 = float(np.nanquantile(ang, 0.95)); i = int(np.nanargmin(np.abs(ang - q95)))
    D = {}
    for j in [i] + st["S3_sweeps"]:
        a = sw[j]; a = a[~S.dual_duplicate_mask(a)]; D[j] = (S.deskew(a, ts, T), S.deskew(a, ts, T, single_pose=True))
    allp = np.concatenate([d[0]["p"] for d in D.values()])
    tp, _, _ = load_tls(allp.min(0) - 2, allp.max(0) + 2); tree = cKDTree(tp)
    q = lambda p: tree.query(p, distance_upper_bound=2.0, workers=-1)[0]
    bands = ((1, 5), (5, 10), (10, 20), (20, 40), (40, 60))
    pool = {k: [] for k in ("r", "e1", "e0")}
    for j in st["S3_sweeps"]:
        d1, d0 = D[j]; m1 = (d1["r"] >= 1); pool["r"].append(d1["r"]); pool["e1"].append(q(d1["p"])); pool["e0"].append(q(d0["p"]))
    r, e1, e0 = (np.concatenate(pool[k]) for k in ("r", "e1", "e0"))
    fmed = lambda e, m: float(np.median(e[m & np.isfinite(e)]))
    m210 = (r >= 2) & (r <= 10)
    W1 = dict(pooled_2_10_deskew=fmed(e1, m210), pooled_2_10_single=fmed(e0, m210),
              stats_deskew=st["S3_median_deskew_m"], stats_single=st["S3_median_noskew_m"])
    W1["PASS"] = bool(abs(W1["pooled_2_10_deskew"] - W1["stats_deskew"]) < 1e-9 and abs(W1["pooled_2_10_single"] - W1["stats_single"]) < 1e-9)
    chart = dict(sweeps=st["S3_sweeps"], bands=[f"{a}-{b}" for a, b in bands],
                 n=[int(((r >= a) & (r < b) & np.isfinite(e1)).sum()) for a, b in bands],
                 deskew_cm=[fmed(e1, (r >= a) & (r < b)) * 100 for a, b in bands],
                 single_cm=[fmed(e0, (r >= a) & (r < b)) * 100 for a, b in bands],
                 share_beyond_2m_deskew=[float((~np.isfinite(e1[(r >= a) & (r < b)])).mean()) for a, b in bands],
                 share_beyond_2m_single=[float((~np.isfinite(e0[(r >= a) & (r < b)])).mean()) for a, b in bands])
    # the chosen sweep
    d1, d0 = D[i]; f1, f0 = q(d1["p"]), q(d0["p"])
    tm = np.median(d1["t"]); t0, t1 = d1["t"].min(), d1["t"].max(); G0, G1 = S.interp(ts, T, np.array([t0, t1]))
    v = np.linalg.norm(G1[:3, 3] - G0[:3, 3]) / (t1 - t0)
    w = np.linalg.norm(Rotation.from_matrix(G0[:3, :3].T @ G1[:3, :3]).as_rotvec()) / (t1 - t0)
    disp = np.linalg.norm(d1["p"] - d0["p"], axis=1); cv = np.abs(d1["t"] - tm) * (v + w * (d1["r"] + 0.124))
    Gj = S.interp(ts, T, d1["t"]) @ S.T_BASE_LIDAR; Gm = S.interp(ts, T, np.array([tm]))[0] @ S.T_BASE_LIDAR
    th = np.linalg.norm(Rotation.from_matrix(np.einsum("ji,njk->nik", Gm[:3, :3], Gj[:, :3, :3])).as_rotvec(), axis=1)
    bound = np.linalg.norm(Gj[:, :3, 3] - Gm[:3, 3], axis=1) + th * d1["r"]
    W2 = dict(share_within=float((disp <= bound + 0.002).mean()), cv_share_within=float((disp <= 1.2 * cv + 0.002).mean()),
              v_m_s=float(v), w_deg_s=float(np.degrees(w)), disp_median_cm=float(np.median(disp) * 100),
              disp_p99_cm=float(np.quantile(disp, 0.99) * 100), bound_median_cm=float(np.median(bound) * 100))
    W2["PASS"] = bool(W2["share_within"] >= 0.99)
    chosen = dict(index=i, rotation_deg=float(ang[i]), rotation_q95_deg=q95, rotation_q50_deg=float(np.nanmedian(ang)),
                  deskew_cm=[fmed(f1, (d1["r"] >= a) & (d1["r"] < b)) * 100 for a, b in bands],
                  single_cm=[fmed(f0, (d0["r"] >= a) & (d0["r"] < b)) * 100 for a, b in bands])
    np.savez(fig / "sweep_deskew.npz", xyz=(d1["p"] - off).astype(np.float32), rgb=ramp(f1))
    np.savez(fig / "sweep_single.npz", xyz=(d0["p"] - off).astype(np.float32), rgb=ramp(f0))
    o = np.median(d1["o"], 0) - off; R = S.interp(ts, T, np.array([tm]))[0, :3, :3]; h = R[:2, 0] / np.linalg.norm(R[:2, 0])
    el, dist = np.radians(72.0), 90.0; tgt = o + np.r_[h * 4.0, -1.7]
    loc = tgt + dist * np.r_[-h * np.cos(el), np.sin(el)]
    cam = dict(loc=loc.tolist(), target=tgt.tolist(), lens=50.0)
    W, H = (800, 500) if smoke else (2400, 1500); tag = "_smoke" if smoke else ""
    base = dict(res=[W, H], samples=16 if smoke else 64, camera=cam, world={"color": [1, 1, 1], "strength": 0.0},
                view="Standard", transparent=True)
    for n in ("deskew", "single"):
        spec = dict(base, out=str(fig / f"sweep_{n}{tag}.png"), layers=[dict(points=str(fig / f"sweep_{n}.npz"), radius=0.07, shader="emission")])
        (fig / f"sweep_{n}{tag}.json").write_text(json.dumps(spec)); blender(fig / f"sweep_{n}{tag}.json")
    res = dict(W1=W1, W2=W2, chosen=chosen, chart=chart, camera=cam, res=[W, H])
    if smoke:
        res["W3"] = camera_check(fig, base, o, cam, W, H, "sweep"); res["W3"]["PASS"] = res["W3"]["error_px"] <= 3.0
    res["PASS"] = all(res[k]["PASS"] for k in ("W1", "W2", "W3") if k in res)
    (fig / f"sweep{tag}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    run = Path(sys.argv[1]); {"site": site, "sweep": sweep}[sys.argv[2]](run, "--smoke" in sys.argv)
