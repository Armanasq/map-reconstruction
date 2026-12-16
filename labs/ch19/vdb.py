"""Chapter 19 lab: VDBFusion on Keble College 04, three input variants at 5 and 10 cm, against the 5 cm voxel means.

    VDB_PYTHON=<python with vdbfusion 0.1.6> python -m labs.ch19.vdb OUT_DIR CH01_DIR CH05_DIR [--smoke]

Steps: labs.ch19.export writes the returns once; labs.ch19.integrate runs VDBFusion in its own environment for each
setting; this module splits each mesh into Chapter 16's 25 m squares by triangle centroid, samples it (one point per
4 cm2) and scores it with Chapter 16's score() (precision and recall at 5 cm, recall within 15 m of the path, paired
block bootstrap over 10 m squares), and the recall of each of Chapter 5's survey classes as in Chapter 17.
Settings (19.1): the Newer College example of the VDBFusion repository (truncation 3 voxels, no space carving, holes
filled, minimum weight 10), at 5 and 10 cm, for every return, duplicates removed and first return only (19.2).
One more mesh, 5 cm, duplicates removed, minimum weight 0, holes not filled, is Chapter 18's straight-line fusion run
by the library. Prediction, not a check: on the
smoke run it gives about Chapter 18's 1.10 million triangles, precision 0.919 and recall 0.116.
Answerability, before this lab was written, from Chapter 18's full run: against the control the paired standard
errors were 0.0087 in precision and 0.0049 in recall, so differences of about 0.024 and 0.014 are detectable; between
two fusions of the same returns they were 0.00015 and 0.00012, so about 0.0004 and 0.0003. Half of all returns are
identical dual copies (Chapter 11: 96 % of pairs equal), so every return against duplicates removed doubles most
weights; 4 % of pairs differ, so first return only removes about 2 % of the returns.

Checks, written before running:
 V1 (known answer, analytic) the sphere of Chapter 2 (R = 1 m, twelve positions 4 m away, 40,000 exact rays each)
    through VDBFusion at 5 cm: median |radial error| of the mesh vertices <= 5 mm with minimum weight 0 and with 10
 V2 (known answer, second implementation) the noise-free plane of Chapter 18 (z = 0.013 m, seen from 3 m above):
    VDBFusion's straight-line distance puts the mesh behind the plane by the amount Chapter 18's code gave for the
    same rule, 2.715 mm, within 1 mm (median signed error of the mesh vertices over |x|, |y| < 1.5 m)
 A1 (accounting) duplicates removed = 202,706,152 returns on the full run (1,484,030 on the smoke run), the counts of
    Chapters 16-18; every integrate call received exactly the returns of its variant (every, every - copies, every -
    later echoes); every copy is one echo of a pair, so copies <= later echoes
 A2 (accounting) every triangle of every mesh is assigned to exactly one 25 m square and sampled there. Squares
    without control returns are not scored, as in Chapter 16; their samples are counted
 R1 (reproduction) the control's precision and recall equal Chapter 16's records to 1e-12
History. The first smoke run passed every check. Its sphere with minimum weight 0 had a median error of 4.1 mm but a
mean of -48.7 mm, and the minimum-weight-0 mesh of the smoke sweeps had 5.3 million triangles and precision 0.648.
Cause test on the sphere's rays: with holes filled the 99th percentile of the error is 164 mm, without it is 7.6 mm,
and the median 2.465 mm and mean 2.38 mm then match Chapter 18's 2.449 and 2.36. Filling holes meshes cubes that
contain voxels no ray updated. The extra mesh was therefore changed, before the full run, from holes filled to holes
not filled, which is what Chapter 18 did; the sphere without filling is now recorded too, and no check changed.
The prediction failed: the extra mesh of the smoke run has 816,832 triangles, precision 0.941 and recall 0.090.
diag_mesh.py found the cause: VDBFusion meshes a cube only if all eight of its voxels were updated, Chapter 18 only
required both voxels of each crossed edge. Chapter 18's fusion under the eight-voxel rule gives 819,861 triangles.
The first full run stopped in the export with a corrupt read: forked workers shared the parent's handle on the
zip archive. diag_race.py: 71 of 80 reads failed with the shared handle, none with one handle per worker. The
export now opens the archive in each worker; the smoke run was repeated before the full run was started again.
SMOKE (--smoke): the 60 sweeps of Chapter 16's smoke run, 200 resamples. Writes vdb.json.
"""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.runrec import RunRecord
from labs.ch13.floor import blocks, boot
import labs.ch15.accumulate as A
import labs.ch16.surfaces as M
import labs.ch18.fusion as F18
import labs.ch19.export as E

VARIANTS = ("every", "dedup", "first")
SETTINGS = [(f"vdb{int(v * 100)}_{var}", v, var, 10.0, 1) for v in (0.05, 0.10) for var in VARIANTS] + [("vdb5_dedup_w0", 0.05, "dedup", 0.0, 0)]
REF = F18.REF
JOBS = int(os.environ.get("VDB_JOBS", "2"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def vdb(args):
    py = os.environ["VDB_PYTHON"]
    return subprocess.Popen([py, "-W", "error", "-m", "labs.ch19.integrate", *map(str, args)], stdout=subprocess.PIPE, text=True,
                            cwd=Path(__file__).resolve().parents[2])


def known(out):
    """V1 and V2: rays written here, fused by VDBFusion in its environment, measured here."""
    from labs.ch02.sphere import origins, scan, measure
    rng = np.random.default_rng(0); parts = [scan(org, 40_000, rng) for org in origins()]
    o = np.concatenate([p[0] for p in parts]); p = np.concatenate([p[1] for p in parts])
    O = np.unique(o, axis=0); G = np.unique(o, axis=0, return_inverse=True)[1].ravel().astype(np.int32); s = np.argsort(G, kind="stable")
    np.savez(out / "sphere_rays.npz", P=p[s], O=O, G=G[s])
    rng = np.random.default_rng(1); o2, p2 = F18.plane(rng, sigma=0.0); np.savez(out / "plane_rays.npz", P=p2, O=o2)
    jobs = [("sphere", w, 1) for w in (0.0, 10.0)] + [("sphere", 0.0, 0), ("plane", 0.0, 1)]
    procs = [vdb(["--rays", out / f"{k}_rays.npz", out / f"{k}_w{int(w)}{'' if fh else '_nofill'}.npz", 0.05, w, fh]) for k, w, fh in jobs]
    for pr in procs:
        pr.communicate()
    if any(pr.returncode for pr in procs):
        raise RuntimeError("VDBFusion on the known answers failed")
    res = {}
    for k, w, fh in jobs:
        tag = f"{k}_w{int(w)}{'' if fh else '_nofill'}"; z = np.load(out / f"{tag}.npz"); Vt, Ft = z["V"], z["T"]; vs = Vt[np.unique(Ft)]
        if k == "sphere":
            m = measure(vs, 0.05)
            res[tag] = dict(median_abs_mm=1e3 * m["median_abs_m"], mean_mm=1e3 * m["mean_m"], p99_abs_mm=1e3 * m["p99_abs_m"], vertices=m["n_vertices"])
        else:
            e = vs[np.all(np.abs(vs[:, :2]) < 1.5, 1), 2] - 0.013
            res["plane_w0"] = dict(median_mm=1e3 * float(np.median(e)), median_abs_mm=1e3 * float(np.median(np.abs(e))), vertices=len(e))
    V1 = dict(PASS=bool(all(res[f"sphere_w{w}"]["median_abs_mm"] <= 5 for w in (0, 10))))
    V2 = dict(expected_mm=-2.715, PASS=bool(abs(res["plane_w0"]["median_mm"] + 2.715) <= 1.0))
    return res, V1, V2


def split_sample(mesh, name, keys, rng):
    """Triangles to squares by centroid; samples per square written as Chapter 16's score() reads them."""
    z = np.load(mesh); Vt, Ft = z["V"], z["T"].astype(np.int64)
    tk = np.floor(Vt[Ft].mean(1)[:, :2] / M.TILE).astype(np.int64)
    u, inv = np.unique(tk, axis=0, return_inverse=True); inv = inv.ravel(); n = 0; extra = 0; ns = 0; out_s = 0
    order = np.argsort(inv, kind="stable"); cut = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(u)))]
    for j, key in enumerate(map(tuple, u)):
        f = Ft[order[cut[j]:cut[j + 1]]]; n += len(f)
        X = M.sample(Vt, f, rng).astype(np.float32); ns += len(X)
        np.save(M.OUT / "samples" / f"{key[0]}_{key[1]}_{name}.npy", X)
        if key not in keys:                                                   # not scored, as in Chapter 16; counted
            extra += 1; out_s += len(X)
    return dict(triangles=len(Ft), assigned=n, squares=len(u), squares_without_control=extra, samples=ns, samples_not_scored=out_s)


def class_recall(out, keys, names, ch01, ch05, TS, TT, nb, rng):
    t = np.load(Path(ch01) / "tls.npz"); G = t["xyz"].astype(np.float64) + t["offset"]
    Lb = np.load(Path(ch05) / "labels.npz"); Lb = Lb[Lb.files[0]]
    path = S.interp(TS, TT, np.arange(TS[0], TS[-1], 0.5))[:, :3, 3]; path = path[np.isfinite(path[:, 0])]
    near = cKDTree(path).query(G, distance_upper_bound=15)[0] < 15; G, Lb = G[near], Lb[near]
    hit = {}
    for m in ("points",) + names:
        P = np.concatenate([np.load(out / "samples" / f"{k[0]}_{k[1]}_{m}.npy") for k in sorted(keys)]).astype(np.float64)
        hit[m] = cKDTree(P).query(G, distance_upper_bound=M.TAU, workers=-1)[0] < M.TAU; del P; log("classes", m)
    kb = blocks(G, 10, G[:, :2].min(0)); res = {}
    for c, cname in ((3, "thin"), (4, "vegetated"), (1, "planar"), (2, "edge")):
        msk = Lb == c
        if msk.sum() == 0:
            continue
        res[cname] = dict(points=int(msk.sum()), control=float(hit["points"][msk].mean()))
        for m in names:
            b0, b1 = boot([kb[msk], kb[msk]], [hit["points"][msk], hit[m][msk]], nb, rng); se = float((b1 - b0).std())
            d = float(hit[m][msk].mean() - hit["points"][msk].mean())
            res[cname][m] = dict(recall=float(hit[m][msk].mean()), diff=d, diff_se=se, differs=bool(abs(d) > 1.96 * se))
    return res


def main(out, ch01, ch05, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True); nb = 200 if smoke else 2000; M.init(out)
    TS, TT = A.TS, A.TT; mesh_dir = out / "meshes"; mesh_dir.mkdir(exist_ok=True)
    cov = np.nonzero(np.isfinite(S.interp(TS, TT, A.SW.t)[:, 0, 0]) & np.isfinite(S.interp(TS, TT, A.SW.t + 0.11)[:, 0, 0]))[0]
    if smoke:
        cov = cov[len(cov) // 2: len(cov) // 2 + 60]
    cfg = dict(smoke=smoke, sweeps=len(cov), settings=SETTINGS, sdf_trunc_voxels=3, space_carving=False, resamples=nb,
               vdbfusion=subprocess.run([os.environ["VDB_PYTHON"], "-c", "import importlib.metadata as m; print(m.version('vdbfusion'))"],
                                        capture_output=True, text=True).stdout.strip())
    with RunRecord(out, cfg, [S.tls_path("kb04"), S.seq_dir("kb04") / "raw/lidar-clouds.zip", Path(ch01) / "tls.npz", Path(ch05) / "labels.npz"]) as rec:
        kd = out / "known"; kd.mkdir(exist_ok=True); res = {}
        res["known"], res["V1"], res["V2"] = known(kd); log("V1", res["V1"], "V2", res["V2"], res["known"])
        E.main(out.parent, smoke); ex = json.loads((out / "export.json").read_text()); res["export"] = ex; log("export", ex)
        runs, pending = {}, list(SETTINGS)
        while pending or runs:
            while pending and len(runs) < JOBS:
                name, v, var, w, fh = pending.pop(0); runs[name] = vdb([out / "chunks", mesh_dir / f"{name}.npz", v, var, w, fh])
            for name in list(runs):
                if runs[name].poll() is not None:
                    if runs[name].returncode:
                        raise RuntimeError(f"VDBFusion {name} failed")
                    pr = runs.pop(name); txt = pr.communicate()[0]; log("integrated", name, txt.strip()[:300])
            time.sleep(2)
        st = {n: json.loads((mesh_dir / f"{n}.json").read_text()) for n, *_ in SETTINGS}
        want = dict(every=ex["every"], dedup=ex["dedup"], first=ex["first"])
        res["A1"] = dict(export=dict(every=ex["every"], dedup=ex["dedup"], first=ex["first"], copies=ex["dup"], later=ex["second"]),
                         integrated={n: st[n]["points"] for n in st})
        res["A1"]["PASS"] = bool(all(st[n]["points"] == want[var] for n, _, var, _, _ in SETTINGS) and ex["dup"] <= ex["second"]
                                 and ex["dedup"] == (1_484_030 if smoke else 202_706_152) and ex["finite_origins"])
        res["runtime"] = {n: dict(integrate_s=s["integrate_s"], extract_s=s["extract_s"], peak_gb=s["peak_gb"], calls=s["calls"],
                                  vertices=s["vertices"], triangles=s["triangles"], sweeps=len(s["sweep"]),
                                  sweep_s_median=float(np.median(s["sweep_s"])), sweep_s_p95=float(np.percentile(s["sweep_s"], 95)),
                                  sweep_s_max=float(np.max(s["sweep_s"])), points_per_sweep_median=float(np.median(s["sweep_points"])))
                          for n, s in st.items()}
        np.savez(out / "per_sweep.npz", **{f"{n}_{k}": np.asarray(s[k]) for n, s in st.items() for k in ("sweep", "sweep_s", "sweep_points", "sweep_rss_gb")})
        # control and samples
        M.init(out); kept = F18.bucket_all(out, cov, set(cov.tolist())); (out / "samples").mkdir(exist_ok=True); keys = set()
        for t in sorted((out / "tiles").iterdir()):
            r = M.reduce_tile((t, M.V5)); k = tuple(int(x) for x in t.name.split("_")); keys.add(k)
            np.save(out / "samples" / f"{k[0]}_{k[1]}_points.npy", r["p"].astype(np.float32))
        shutil.rmtree(out / "tiles"); rng = np.random.default_rng(1900); res["split"] = {}
        names = tuple(n for n, *_ in SETTINGS)
        for n in names:
            res["split"][n] = split_sample(mesh_dir / f"{n}.npz", n, keys, rng); log("sampled", n, res["split"][n])
        for k in keys:                                                        # squares a method does not reach hold no samples
            for m in ("points",) + names:
                f = out / "samples" / f"{k[0]}_{k[1]}_{m}.npy"
                if not f.exists():
                    np.save(f, np.zeros((0, 3), np.float32))
        res["A2"] = dict(PASS=bool(all(s["assigned"] == s["triangles"] for s in res["split"].values())), returns_bucketed=kept)
        keys = sorted(keys); M.METHODS = ("points",) + names; sc = M.score(out, keys, nb, TS, TT)
        s = {m: dict(samples=sc["n_p"][m], precision=sc["hits_p"][m] / sc["n_p"][m], recall=sc["hits_r"][m] / sc["n_r"]) for m in M.METHODS}
        pairs = [(n, "points") for n in names]
        for v in (5, 10):
            pairs += [(f"vdb{v}_every", f"vdb{v}_dedup"), (f"vdb{v}_first", f"vdb{v}_dedup")]
        pairs += [("vdb10_dedup", "vdb5_dedup"), ("vdb5_dedup", "vdb5_dedup_w0")]
        pr = {}
        for a_, b_ in pairs:
            ia, ib = M.METHODS.index(a_), M.METHODS.index(b_); d = {}
            for q, bs in (("precision", sc["bp"]), ("recall", sc["br"])):
                d[q] = s[a_][q] - s[b_][q]; d[q + "_se"] = float((bs[ia] - bs[ib]).std())
                d[q + "_differs"] = bool(abs(d[q]) > 1.96 * d[q + "_se"]); d["mde_" + q] = 2.8 * d[q + "_se"]
            pr[f"{a_}-{b_}"] = d
        res["scores"], res["pairs"] = s, pr
        ref = REF[smoke]
        res["R1"] = dict(precision=s["points"]["precision"], recall=s["points"]["recall"], expected=ref,
                         PASS=bool(abs(s["points"]["precision"] - ref[0]) < 1e-12 and abs(s["points"]["recall"] - ref[1]) < 1e-12))
        log("classes"); res["classes"] = class_recall(out, keys, names, ch01, ch05, TS, TT, nb, np.random.default_rng(1919))
        shutil.rmtree(out / "samples"); shutil.rmtree(out / "chunks")
        res["PASS"] = bool(all(res[c]["PASS"] for c in ("V1", "V2", "A1", "A2", "R1"))); rec.extra["PASS"] = res["PASS"]
        (out / "vdb.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("classes",)}, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], a[1], a[2], "--smoke" in sys.argv)
