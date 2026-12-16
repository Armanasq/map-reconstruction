"""Chapter 19, lab: the map growing over the sequence, as an animated image.

    VDB_PYTHON=<python with vdbfusion> python -W error -m labs.ch19.grow RUNS_DIR ASSETS_DIR [--smoke]

Exports the returns as labs.ch19.export does, fuses them with duplicates removed at 10 cm with the stated-rule
settings (the vdb10_dedup setting of labs.ch19.vdb), and extracts the mesh after every K-th sweep: 40 frames on the
full run, 4 on the smoke run. Each frame is drawn from the south-west with the vertices coloured by their distance to
the survey (the survey only colours the picture) and the path walked so far drawn in red.

Checks, written before the first run:
- G1, reproduction: the last frame has as many triangles as labs.ch19.vdb's vdb10_dedup mesh of the same run kind
  (5,070,608 on the full run), since the same returns are fused with the same settings in the same order
- G2, accounting: the number of frames is ceil(sweeps / K)

Writes RUNS_DIR/ch19/grow/{smoke,full}/grow.json and ASSETS_DIR/grow.webp.
"""
import json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw
from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord
import labs.ch15.accumulate as A
import labs.ch19.export as E
import labs.ch19.render as R


def main(runs, assets, smoke):
    tag = "smoke" if smoke else "full"; root = Path(runs) / "ch19/grow"; out = root / tag; out.mkdir(parents=True, exist_ok=True)
    fd = out / "frames"; shutil.rmtree(fd, ignore_errors=True); fd.mkdir()
    ref = json.loads((Path(runs) / "ch19/vdb" / tag / "vdb.json").read_text())["runtime"]["vdb10_dedup"]["triangles"]
    A.init(); TS, TT = A.TS, A.TT
    with RunRecord(out, dict(smoke=smoke, voxel_m=0.10, variant="dedup", min_weight=10.0, fill_holes=True), [S.tls_path("kb04")]) as rec:
        E.main(root, smoke); ex = json.loads((out / "export.json").read_text()); n = ex.get("sweeps")
        K = 15 if smoke else 171
        env = dict(os.environ, VDB_FRAMES=f"{K}:{fd}")
        subprocess.run([os.environ["VDB_PYTHON"], "-W", "error", "-m", "labs.ch19.integrate", str(out / "chunks"), str(out / "last.npz"),
                        "0.1", "dedup", "10", "1"], check=True, env=env)
        st = json.loads((out / "last.json").read_text()); n = len(st["sweep"]); shutil.rmtree(out / "chunks")
        files = sorted(fd.glob("*.npz")); last = np.load(files[-1])
        res = dict(sweeps=n, K=K, frames=len(files), triangles_last=int(last["triangles"]), triangles_vdb=ref)
        res["G1"] = dict(PASS=bool(res["triangles_last"] == ref)); res["G2"] = dict(PASS=bool(len(files) == -(-n // K)))
        G = xyz(read_pcd(S.tls_path("kb04"))).astype(np.float64); gmin, gmax = G.min(0), G.max(0); tg = cKDTree(G); del G
        t_sw = np.asarray(st["sweep"]); Rw = R.frame(45, 35); V = last["V"].astype(np.float64); box = R.bounds(V, Rw)
        px = (box[1] - box[0]) / 960; imgs = []
        path = S.interp(TS, TT, A.SW.t[t_sw])[:, :3, 3]
        for f in files:
            z = np.load(f); V = z["V"].astype(np.float64); d = tg.query(V, workers=-1)[0]; d[~np.all((V >= gmin) & (V <= gmax), 1)] = np.nan
            im = Image.fromarray(R.raster(V, R.colours(d, z["N"].astype(np.float64), Rw), Rw, box, px, (250, 250, 250)))
            P = R.project(path[: int(z["sweeps"])], Rw); xy = np.c_[(P[:, 0] - box[0]) / px, (box[3] - P[:, 1]) / px]
            ImageDraw.Draw(im).line([tuple(p) for p in xy[np.isfinite(xy[:, 0])]], fill=(200, 30, 30), width=3); imgs.append(im)
        dst = Path(assets) / "grow.webp"; Path(assets).mkdir(parents=True, exist_ok=True)
        imgs[0].save(dst, save_all=True, append_images=imgs[1:], duration=[300] * (len(imgs) - 1) + [2500], loop=0, quality=70)
        res["bytes"] = dst.stat().st_size; shutil.rmtree(fd)
        res["PASS"] = bool(res["G1"]["PASS"] and res["G2"]["PASS"]); rec.extra["PASS"] = res["PASS"]
        (out / "grow.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], a[1], "--smoke" in sys.argv)
