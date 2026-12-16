"""Chapter 19, step 2 of 3: VDBFusion over an export of labs.ch19.export, one setting at a time.

    python -m labs.ch19.integrate CHUNKS_DIR OUT.npz VOXEL_M VARIANT [MIN_WEIGHT] [FILL_HOLES]
    python -m labs.ch19.integrate --rays RAYS.npz OUT.npz VOXEL_M [MIN_WEIGHT] [FILL_HOLES]

Runs in its own environment with the PyPI wheel vdbfusion 0.1.6 (Python 3.10); it needs only numpy and vdbfusion.
VARIANT: every (all returns), dedup (without the copies of bit 0, the input of Chapters 16-18) or first (without the
later echo of bit 1). The stated rule for the settings (19.1) is the Newer College example of the VDBFusion repository
(examples/python/config/newer_college.yaml): sdf_trunc = 3 voxels, space_carving False, fill_holes True,
min_weight 10, constant weight 1. Its ranges, 1-200 m, are replaced by the course's 1-60 m, which the export applies.
Each group of returns with one timestamp is integrated in one call, with the sensor position at that time as origin.
Writes OUT.npz (V float64 vertices, T int32 triangles) and OUT.json (points and calls integrated, seconds and peak
memory per sweep, extraction time). --rays integrates a file of rays (P, O with one origin per ray or per group G).
With VDB_FRAMES=K:DIR in the environment, the mesh is also extracted after every K-th sweep and after the last, and its
vertices and vertex normals are written to DIR/NNNN.npz (float32) with the sweep count, for labs.ch19.grow.
"""
import json, os, resource, sys, time
from pathlib import Path
import numpy as np
from vdbfusion import VDBVolume

MASK = {"every": 0, "dedup": 1, "first": 2}


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def volume(v):
    return VDBVolume(voxel_size=v, sdf_trunc=3 * v, space_carving=False)


def integrate_groups(vol, P, G, O):
    """One integrate call per run of equal G (P is sorted by G)."""
    cut = np.r_[0, np.nonzero(np.diff(G))[0] + 1, len(G)]
    for c0, c1 in zip(cut[:-1], cut[1:]):
        vol.integrate(np.ascontiguousarray(P[c0:c1]), np.ascontiguousarray(O[G[c0]]))
    return len(cut) - 1


def normals(V, T):
    """Area-weighted vertex normals, unit length."""
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    N = np.stack([np.bincount(T.ravel(), np.repeat(n[:, k], 3), len(V)) for k in range(3)], 1)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def frame(vol, d, k, min_weight, fill_holes):
    Vt, Ft = vol.extract_triangle_mesh(fill_holes=fill_holes, min_weight=min_weight); V = np.asarray(Vt); T = np.asarray(Ft)
    np.savez(Path(d) / f"{k:04d}.npz", V=V.astype(np.float32), N=normals(V, T).astype(np.float32), sweeps=k, triangles=len(T))


def extract(vol, out, stats, min_weight, fill_holes):
    t0 = time.time(); Vt, Ft = vol.extract_triangle_mesh(fill_holes=fill_holes, min_weight=min_weight)
    Vt, Ft = np.asarray(Vt, np.float64), np.asarray(Ft, np.int32)
    stats.update(extract_s=round(time.time() - t0, 1), vertices=len(Vt), triangles=len(Ft), peak_gb=round(rss_gb(), 2),
                 min_weight=min_weight, fill_holes=fill_holes)
    np.savez(out, V=Vt, T=Ft); Path(out).with_suffix(".json").write_text(json.dumps(stats))
    print(json.dumps({k: v for k, v in stats.items() if not isinstance(v, list)}))


def main(chunks, out, v, variant, min_weight=10.0, fill_holes=True):
    vol = volume(v); bit = MASK[variant]; st = dict(voxel_m=v, variant=variant, points=0, calls=0, sweep=[], sweep_s=[], sweep_points=[], sweep_rss_gb=[])
    fr = os.environ.get("VDB_FRAMES"); K, fd = (int(fr.split(":", 1)[0]), fr.split(":", 1)[1]) if fr else (0, None); done = 0
    t0 = time.time()
    for f in sorted(Path(chunks).glob("*.npz")):
        z = np.load(f); P, G, O, F, SI = z["P"], z["G"], z["O"], z["F"], z["S"]
        keep = (F & bit) == 0 if bit else np.ones(len(F), bool); P, G = P[keep], G[keep]
        sw = SI[G]; cut = np.r_[0, np.nonzero(np.diff(sw))[0] + 1, len(sw)]
        for c0, c1 in zip(cut[:-1], cut[1:]):
            ts = time.time(); st["calls"] += integrate_groups(vol, P[c0:c1], G[c0:c1], O)
            st["sweep"].append(int(sw[c0])); st["sweep_s"].append(round(time.time() - ts, 4)); st["sweep_points"].append(int(c1 - c0))
            st["sweep_rss_gb"].append(round(rss_gb(), 3)); done += 1
            if K and done % K == 0:
                frame(vol, fd, done, min_weight, fill_holes)
        st["points"] += len(P)
    st["integrate_s"] = round(time.time() - t0, 1)
    if K and done % K:
        frame(vol, fd, done, min_weight, fill_holes)
    extract(vol, out, st, min_weight, fill_holes)


def rays(path, out, v, min_weight=0.0, fill_holes=True):
    z = np.load(path); P, O = z["P"], z["O"]; G = z["G"] if "G" in z.files else np.arange(len(P))
    vol = volume(v); t0 = time.time(); st = dict(voxel_m=v, points=len(P), calls=integrate_groups(vol, P, G, O))
    st["integrate_s"] = round(time.time() - t0, 1); extract(vol, out, st, min_weight, fill_holes)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "--rays":
        rays(a[1], a[2], float(a[3]), *(float(a[4]),) if len(a) > 4 else (), *((a[5] == "1"),) if len(a) > 5 else ())
    else:
        main(a[0], a[1], float(a[2]), a[3], *(float(a[4]),) if len(a) > 4 else (), *((a[5] == "1"),) if len(a) > 5 else ())
