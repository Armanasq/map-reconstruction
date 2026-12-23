"""Why does the corrected rule of visibility remove points that are in view? (Section 37.5)

    python -W error -m labs.ch37.diag_surface OUT_DIR COLOUR_DIR [--smoke] [--budget SECONDS]

COLOUR_DIR holds map.npy and survey.npz of diag_colour.py's whole walk. The images are the 102 of diag_cell's B3, and hidden and seen are judged
there: by the 1 cm survey seen from the camera. An outside check had removed points off the surface and moved the others onto it, in 9 of the images,
with its own witness: 25 % of the seen points within 10 cm of the survey were removed, 18 % without the rest of the map, 2 % on the surface.

The corrected rule is given three maps, and judged on the same points: those within 10 cm of the survey, in view in all three.
 as it is      the map
 on surface    without the points further than 10 cm from the survey
 snapped       and every remaining point moved to its nearest survey point
Rules, written before the first run of this program:
 bookkeeping, or nothing below is used: hidden, seen, hidden kept and seen removed are those of diag_cell's record, summed over the images, exactly.
 H_surface: the map's distance from the surface (points off it, and its thickness) is why seen points are removed, if the snapped map loses at most a
 quarter of what the map as it is loses, with the bootstrap over images 3 standard errors below that quarter, and still lets at most 2 % of
 the hidden points through (a rule that hides nothing would also lose nothing).
 The difference between the first two maps is the share of the points off the surface, the difference between the last two that of the thickness.
Snapping uses the survey. It is a test of the rule's cause and no way to build a map.
SMOKE (--smoke): the first 6 of the 102 images, bookkeeping not judged.
"""
import argparse, json, os, time, zipfile
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np

from labs.ch37 import colour as CO, diag_cell as DC
from recon3d import spires as SP
from recon3d.runrec import RunRecord

ROOT = Path(__file__).resolve().parents[2]; MAPS = ("as_it_is", "on_surface", "snapped")


def survey_blocks():
    """The survey sorted by 10 m square, as diag_cell.load_survey, without the colours and in less memory."""
    p = SP.tls_path("kb04"); rec = np.dtype([("i", "<f4"), ("rgb", "<u4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("pad", "<u4")]); n = 64_603_395; off = os.path.getsize(p) - n * rec.itemsize
    P = np.empty((n, 3), np.float32)
    for a in range(0, n, 3_000_000):
        q = np.fromfile(p, rec, min(3_000_000, n - a), offset=off + a * rec.itemsize)
        for j, f in enumerate("xyz"):
            P[a:a + len(q), j] = q[f]
    B = DC.Blocks(P)
    for j in range(3):
        P[:, j] = P[B.order, j]
    B.order = None; return P, B


def main(out, colour, smoke, budget):
    t = time.time(); log = out / "images.jsonl"; ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
    with zipfile.ZipFile(SP.seq_dir("kb04") / "raw/images.zip") as z:
        jobs = DC.jobs_of(z, ts, ts[0] + 1, ts[-1] - 1)[::20]
    jobs = jobs[:6] if smoke else jobs; done = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    if len(done) < len(jobs):
        M = np.load(colour / "map.npy"); S = np.load(colour / "survey.npz"); on_, X = np.isfinite(S["d"]), S["xyz"]; BM = DC.Blocks(M); P, B = survey_blocks(); cams = CO.cameras(); print("loaded", round(time.time() - t), "s", flush=True)
    for c, name, ti in jobs[len(done):]:
        if time.time() - t > budget:
            raise SystemExit(3)
        Tc = SP.T_CAM_LIDAR[c] @ np.linalg.inv(SP.T_BASE_LIDAR) @ np.linalg.inv(SP.interp(ts, T, [ti])[0]); cam = cams[c]; to = lambda q: q @ Tc[:3, :3].T + Tc[:3, 3]
        at = np.sort(np.concatenate([BM.order[s] for s in BM.near(np.linalg.inv(Tc)[:3, 3], CO.DMAX)])); Pc = to(M[at]); i0, uv = CO.visible(cam, Pc, False); at, Pc = at[i0], Pc[i0]; d = np.linalg.norm(Pc, axis=1)
        im = DC.survey_image(cam, Tc, P, B); px = CO.fine_pixels(uv); hid = CO.hidden(im, px, d - np.maximum(0.5, 0.05 * d)); seen = ~CO.hidden(im, px, d - np.maximum(CO.TOL, CO.TOL_REL * d)); del im
        on = on_[at]; Q = to(X[at[on]].astype(np.float64)); keep = {}; keep["as_it_is"] = DC.kept(cam, Pc, "closed")
        for m, q in (("on_surface", Pc[on]), ("snapped", Q)):
            keep[m] = np.zeros(len(at), bool); keep[m][on] = DC.kept(cam, q, "closed")
        view = np.zeros(len(at), bool); view[on] = DC.kept(cam, Q, "none"); s, h = seen & view, hid & view
        o = dict(image=name, projecting=len(at), off_surface=int((~on).sum()), hidden=int(hid.sum()), seen=int(seen.sum()), closed_hidden_kept=int((hid & keep["as_it_is"]).sum()), closed_seen_removed=int((seen & ~keep["as_it_is"]).sum()),
                 seen_on=int(s.sum()), hidden_on=int(h.sum()), **{f"seen_removed_{m}": int((s & ~k).sum()) for m, k in keep.items()}, **{f"hidden_kept_{m}": int((h & k).sum()) for m, k in keep.items()})
        done.append(o)
        with open(log, "a") as fh:
            fh.write(json.dumps(o) + "\n")
        print(name, round(time.time() - t), "s", flush=True)
    V = {k: np.array([o[k] for o in done], float) for k in done[0] if k != "image"}; res = dict(images=len(done), off_surface_pct=100 * V["off_surface"].sum() / V["projecting"].sum(), counts={k: int(v.sum()) for k, v in V.items()})
    ref = json.loads((ROOT / "results/ch37/diag_cell/full.json").read_text())["B3"]["counts"]; same = {k: int(V[k].sum()) - ref[k] for k in ("projecting", "hidden", "seen", "closed_hidden_kept", "closed_seen_removed")}
    res["bookkeeping"] = dict(differences=same, PASS=None if smoke else not any(same.values())); rng = np.random.default_rng(3702); draws = rng.integers(0, len(done), (1000, len(done)))
    share = lambda a, b, ix: 100 * V[a][ix].sum(-1) / V[b][ix].sum(-1); every = np.arange(len(done))
    for m in MAPS:
        res[m] = {f"{x}_pct": [float(share(f"{x}_{m}", y, every)), float(share(f"{x}_{m}", y, draws).std())] for x, y in (("seen_removed", "seen_on"), ("hidden_kept", "hidden_on"))}
    left = lambda ix: V["seen_removed_snapped"][ix].sum(-1) / V["seen_removed_as_it_is"][ix].sum(-1); r = [float(left(every)), float(left(draws).std())]
    res.update(left_of_the_removals=r, H_surface=bool(r[0] + 3 * r[1] <= 0.25 and res["snapped"]["hidden_kept_pct"][0] <= 2)); print(json.dumps(res, indent=1), flush=True); return dict(res, rows=done)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("colour"); a.add_argument("--smoke", action="store_true"); a.add_argument("--budget", type=float, default=1e9); a = a.parse_args()
    out = Path(a.out) / ("smoke" if a.smoke else "full"); out.mkdir(parents=True, exist_ok=True); seq = SP.seq_dir("kb04")
    with RunRecord(out, dict(smoke=a.smoke), [seq / "raw/images.zip", seq / "raw/lidar-clouds.zip", seq / "processed/trajectory/gt-tum.txt", SP.tls_path("kb04")]):
        (out / "diag_surface.json").write_text(json.dumps(main(out, Path(a.colour), a.smoke, a.budget), indent=1))
