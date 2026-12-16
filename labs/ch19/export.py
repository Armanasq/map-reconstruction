"""Chapter 19, step 1 of 3: the returns of the walk, with their sensor origins and echo flags, for VDBFusion.

    python -m labs.ch19.export OUT_DIR [--smoke]

The returns of Chapters 16 to 18: every covered sweep, ranges 1-60 m, each placed with the pose at its own time. Unlike
those chapters, the identical copies of dual returns are kept and flagged, so that the three input variants of 19.2
can be cut from one export:
  bit 0  the copy that recon3d.spires.dual_duplicate_mask removes (Chapters 16-18 drop it)
  bit 1  the later-stamped echo of a (ring, azimuth) pair, the last return (Chapter 11, F4: the earlier-stamped echo
         is the nearer in every differing pair)
Returns that share a timestamp share a sensor origin; each group is integrated in one call with that origin.
Writes OUT_DIR/{smoke,full}/chunks/NNNN.npz (P float64 n x 3, G int32 group of each return, O float64 origin of each
group, F uint8 flags, S int32 sweep index of each group) and export.json with the counts.
SMOKE (--smoke): the 60 sweeps of Chapter 16's smoke run.
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from recon3d import spires as S
from recon3d.pcd import xyz
from labs.ch14.deskew import world
import labs.ch15.accumulate as A


def second_echo_mask(a, az_tol_deg=0.05):
    """True for the later-stamped point of each (ring, azimuth) pair, identical or not."""
    p = xyz(a); ring = a["ring"].astype(np.int64); t = a["timestamp"].astype(np.float64)
    az = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360
    o = np.lexsort((az, ring)); sec = np.zeros(len(a), bool)
    same = np.nonzero((ring[o][1:] == ring[o][:-1]) & (np.diff(az[o]) < az_tol_deg))[0]
    i, j = o[same], o[same + 1]
    sec[np.where(t[i] > t[j], i, j)] = True
    return sec


def sweep(i):
    a = A.SW[i]; p = xyz(a).astype(np.float64); r = np.linalg.norm(p, axis=1)
    f = S.dual_duplicate_mask(a).astype(np.uint8) | (second_echo_mask(a).astype(np.uint8) << 1)
    k = np.isfinite(r) & (r >= 1) & (r <= 60); t = a["timestamp"][k].astype(np.float64)
    w = world(p[k], t, A.TS, A.TT, "point"); ok = np.isfinite(w[:, 0]); w, t, f = w[ok], t[ok], f[k][ok]
    o = np.argsort(t, kind="stable"); w, t, f = w[o], t[o], f[o]
    tu, g = np.unique(t, return_inverse=True)
    O = (S.interp(A.TS, A.TT, tu) @ S.T_BASE_LIDAR)[:, :3, 3]
    return w, g.astype(np.int32), O, f


def chunk(job):
    cid, idx, out = job; P, G, O, F, SI, ng = [], [], [], [], [], 0
    for i in idx:
        w, g, o, f = sweep(i); P.append(w); G.append(g + ng); O.append(o); F.append(f); SI.append(np.full(len(o), i, np.int32)); ng += len(o)
    P, G, O, F, SI = (np.concatenate(x) for x in (P, G, O, F, SI))
    np.savez(out / f"{cid:04d}.npz", P=P, G=G, O=O, F=F, S=SI)
    return dict(returns=len(P), dup=int((F & 1).sum()), second=int((F & 2 > 0).sum()), groups=int(ng),
                both=int((((F & 1) > 0) & ((F & 2) > 0)).sum()), finite_origins=bool(np.isfinite(O).all()))


def main(out, smoke):
    out = Path(out) / ("smoke" if smoke else "full"); (out / "chunks").mkdir(parents=True, exist_ok=True)
    if getattr(A, "SW", None) is None:
        A.init()
    for f in (out / "chunks").glob("*.npz"):
        f.unlink()
    cov = np.nonzero(np.isfinite(S.interp(A.TS, A.TT, A.SW.t)[:, 0, 0]) & np.isfinite(S.interp(A.TS, A.TT, A.SW.t + 0.11)[:, 0, 0]))[0]
    if smoke:
        cov = cov[len(cov) // 2: len(cov) // 2 + 60]
    t0 = time.time(); jobs = [(k, c.tolist(), out / "chunks") for k, c in enumerate(np.array_split(cov, max(len(cov) // 40, 1)))]
    with Pool(16, initializer=A.init) as pool:                      # each worker opens the archive itself (diag_race.py)
        R = pool.map(chunk, jobs, chunksize=1)
    tot = {k: sum(r[k] for r in R) for k in ("returns", "dup", "second", "groups", "both")}
    tot.update(sweeps=len(cov), chunks=len(R), finite_origins=all(r["finite_origins"] for r in R), seconds=round(time.time() - t0, 1),
               every=tot["returns"], dedup=tot["returns"] - tot["dup"], first=tot["returns"] - tot["second"])
    (out / "export.json").write_text(json.dumps(tot, indent=1)); print(json.dumps(tot))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
