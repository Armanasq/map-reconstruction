"""Cause test for the smoke run's minimum-weight-0 VDBFusion mesh having fewer triangles than Chapter 18's
(816,832 against 1,099,588 on the 60 smoke sweeps, holes not filled in both).

    VDB_PYTHON=<python with vdbfusion> python -m labs.ch19.diag_mesh OUT_DIR

What the source shows (VDBFusion 0.1.6, VDBVolume.cpp and MarchingCubes.cpp): distances are evaluated at the voxel
centre (i + 1/2) v, the same centres as Chapter 18. With holes not filled, a cube is meshed
only if all eight of its voxels have weight, where Chapter 18 keeps a face if both voxels of every edge it crosses do.
Test 1, the sphere of Chapter 2 (dense, every voxel near the surface seen): the unique vertices of VDBFusion and of
Chapter 18 with either rule. Test 2, the 60 smoke sweeps: Chapter 18's straight-line fusion meshed with its own rule
and with the eight-voxel rule. Prediction, written before test 2: the eight-voxel rule removes at least two thirds
of the gap between Chapter 18's 1,099,588 triangles and VDBFusion's 816,832; what remains is the traversal.
Correction, 22 Dec 2026: this docstring first said that OpenVDB's DDA walks cells centred at i v, half a voxel off. That is
wrong: math/DDA.h takes Coord::floor(pos), so cell i covers [i v, (i + 1) v). Vertical rays at x = y = 0.07 m with
v = 0.1 m give a mesh whose first vertex is at 0.05 m, the centre of the cell they cross. The remaining 3,029 triangles
(819,861 against 816,832) therefore have no tested cause.
"""
import json, os, subprocess, sys, tempfile
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from skimage.measure import marching_cubes
import labs.ch18.fusion as F
import labs.ch16.surfaces as M
from labs.ch02.sphere import origins, scan

VDB_SMOKE_TRIANGLES, CH18_SMOKE_TRIANGLES = 816_832, 1_099_588


def strict_mesh_from(D, W, lo, v):
    vs, fs, _, _ = marching_cubes(D, level=0.0, spacing=(v, v, v))
    o = W > 0; c = np.clip(np.floor((vs / v)[fs].mean(1)).astype(int), 0, np.array(o.shape) - 2); good = np.ones(len(fs), bool)
    for d in range(8):
        good &= o[tuple((c + np.array([(d >> i) & 1 for i in range(3)])).T)]
    fs = fs[good]; used = np.unique(fs); remap = np.full(len(vs), -1); remap[used] = np.arange(len(used))
    return (vs[used] + lo + v / 2).astype(np.float32), remap[fs].astype(np.int32)


def unique_vertices(Vt, Ft):
    return len(np.unique(np.round(Vt[np.unique(Ft)] / 1e-5).astype(np.int64), axis=0))


def sphere():
    rng = np.random.default_rng(0); parts = [scan(org, 40_000, rng) for org in origins()]
    o = np.concatenate([p[0] for p in parts]); p = np.concatenate([p[1] for p in parts])
    O, G = np.unique(o, axis=0, return_inverse=True); G = G.ravel().astype(np.int32); s = np.argsort(G, kind="stable")
    with tempfile.TemporaryDirectory() as td:
        np.savez(Path(td) / "rays.npz", P=p[s], O=O, G=G[s])
        subprocess.run([os.environ["VDB_PYTHON"], "-W", "error", "-m", "labs.ch19.integrate", "--rays", str(Path(td) / "rays.npz"),
                        str(Path(td) / "m.npz"), str(F.V), "0", "0"], check=True, capture_output=True, cwd=Path(__file__).resolve().parents[2])
        z = np.load(Path(td) / "m.npz"); res = dict(vdbfusion=unique_vertices(z["V"], z["T"]))
    key, D, W, _ = F.fuse(o, p, "euclid"); k = F.A.unpack(key); lo, hi = k[:, :2].min(0) - F.BLOCK, k[:, :2].max(0) + F.BLOCK
    res["ch18_edge_rule"] = unique_vertices(*F.mesh(key, D, W, lo, hi)); F.mesh_from = strict_mesh_from
    res["ch18_eight_voxel_rule"] = unique_vertices(*F.mesh(key, D, W, lo, hi)); return res


def smoke_triangles(out):
    """Chapter 18's tiles of the smoke sweeps, straight-line distance only; triangles summed over tiles."""
    M.init(out); F.KINDS = ("euclid",)
    cov = np.nonzero(np.isfinite(F.S.interp(F.A.TS, F.A.TT, F.A.SW.t)[:, 0, 0]) & np.isfinite(F.S.interp(F.A.TS, F.A.TT, F.A.SW.t + 0.11)[:, 0, 0]))[0]
    cov = cov[len(cov) // 2: len(cov) // 2 + 60]; F.bucket_all(out, cov, set(cov.tolist()))
    tiles = sorted((out / "tiles").iterdir()); names = {t.name: t for t in tiles}; (out / "samples").mkdir(exist_ok=True); jobs = []
    for i, t in enumerate(tiles):
        a, b = (int(x) for x in t.name.split("_"))
        jobs.append((t, [names[f"{a + dx}_{b + dy}"] for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy) and f"{a + dx}_{b + dy}" in names], 1800 + i))
    with Pool(3, maxtasksperchild=1) as pool:
        return sum(s["euclid"]["triangles"] for s in pool.map(F.tile_job, jobs))


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); keep = F.mesh_from
    res = dict(sphere=sphere()); F.mesh_from = keep
    res["smoke_edge_rule"] = smoke_triangles(out / "edge"); F.mesh_from = strict_mesh_from
    res["smoke_eight_voxel_rule"] = smoke_triangles(out / "eight"); F.mesh_from = keep
    res["vdbfusion_smoke"], res["ch18_smoke_record"] = VDB_SMOKE_TRIANGLES, CH18_SMOKE_TRIANGLES
    gap = res["smoke_edge_rule"] - VDB_SMOKE_TRIANGLES; res["gap_closed_by_rule"] = (res["smoke_edge_rule"] - res["smoke_eight_voxel_rule"]) / gap
    res["held"] = bool(res["smoke_edge_rule"] == CH18_SMOKE_TRIANGLES and res["gap_closed_by_rule"] >= 2 / 3)
    (out / "diag_mesh.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1])
