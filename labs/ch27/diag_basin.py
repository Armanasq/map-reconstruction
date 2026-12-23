"""Chapter 27: are the narrow basins at small separations a property of the sweeps or of the normals?

    python -W error -m labs.ch27.diag_basin PART_JSON PAIRS_JSON [--sep 1,5,20] [--every 4] [--start 0]     (start 0 to 3: 4 parts)
    python -m labs.ch27.diag_basin OUT_JSON --merge PART_JSON ...                                           (the summary)

PAIRS_JSON is the lab's stored record of its trials (runs/ch27/full/pairs.json, results/ch27/ARTEFACTS.json gives its sha256).
The trials are the lab's own: the same source sweeps, the same random starts from the same seeds, Open3D's point-to-plane
ICP with the lab's settings. Each is run twice, and only the target normals differ:
 lab   Open3D's rule, up to 20 neighbours within 1 m
 k20   the 20 nearest neighbours at any distance (recon3d.register.normals)
A trial returns if it ends within 5 cm and 0.5 deg of the pose that the same normals reach from the reference start.
Trials that do not return, from starts up to 1 m or 10 deg off, are run on for up to 1,000 iterations with tolerances of
1e-12, to tell a registration that was stopped early from one that sits in another minimum. For at most two of them per
pair and rule the cost is then measured along the straight path between the two end poses, with new partners at every point:
mean of min(|r|, 1 m)^2, unmatched points counting 1 m^2.

Known answer, written before running: with the lab's normals every trial gives the lab's stored verdict, and the median
difference in distance is below 1e-9 m.
Rule, written after a first look at 15 pairs one sweep apart (every fourth of the lab's) and before any other pair was
looked at: the two rules are compared on the same trials. If the k20 normals bring the share that
returns from 0.25 m, 0.5 m, 5 deg and 10 deg at one sweep's separation above 0.9 where the lab's are below it, the narrow
basins belong to the normals. If not, they belong to the sweeps, and the ring sampling stays the candidate.
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from labs.ch27 import register as R
from recon3d.register import normals, transform

reg = o3d.pipelines.registration
NEAR = (("t", 0.25), ("t", 0.5), ("t", 1.0), ("r", 5.0), ("r", 10.0))


def register(S, T, T0, to_the_end=False):
    c = reg.ICPConvergenceCriteria(1e-12, 1e-12, 1000) if to_the_end else reg.ICPConvergenceCriteria(max_iteration=R.ITERS)
    return reg.registration_icp(S, T, R.MAXD, T0, reg.TransformationEstimationPointToPlane(), c).transformation


def cost(P, Q, N, tree, T):
    X = transform(T, P); d, j = tree.query(X, distance_upper_bound=R.MAXD); ok = np.isfinite(d)
    r = np.einsum("ij,ij->i", X[ok] - Q[j[ok]], N[j[ok]])
    return float((np.sum(np.minimum(np.abs(r), 1.0) ** 2) + np.sum(~ok)) / len(ok))


def between(A, B, s):
    """The pose at share s of the way from A (0) to B (1)."""
    D = B @ np.linalg.inv(A); M = np.eye(4)
    M[:3, :3] = Rotation.from_rotvec(s * Rotation.from_matrix(D[:3, :3]).as_rotvec()).as_matrix(); M[:3, 3] = s * D[:3, 3]
    return M @ A


def job(args):
    i, k = args; ps, Gs = R.sweep(i); pt, Gt = R.sweep(i + k); S, lab = R.cloud(ps, R.VOX), R.cloud(pt, R.VOX)
    ref = np.linalg.inv(Gt) @ Gs; rng = np.random.default_rng(2700 + 1000 * k + i)
    P, Q = np.asarray(S.points), np.asarray(lab.points); tree = cKDTree(Q)
    k20 = o3d.geometry.PointCloud(lab.points); k20.normals = o3d.utility.Vector3dVector(normals(Q)); rule = dict(lab=lab, k20=k20)
    base = {m: register(S, x, ref) for m, x in rule.items()}; end = {m: register(S, x, ref, True) for m, x in rule.items()}
    out = dict(i=i, k=k, vs_ref={m: R.err(ref, b) for m, b in base.items()}, trials=[], paths=[]); drawn = dict(lab=0, k20=0)
    within = lambda e: bool(e[0] < R.TOL_T and e[1] < R.TOL_R)
    for kind, levels in (("t", R.TLEV), ("r", R.RLEV)):
        for level in levels:
            for draw in range(8):
                T0 = ref @ R.perturb(rng, kind, level)
                if level in (0.0, 90.0):
                    continue
                for m in rule:
                    T = register(S, rule[m], T0); e = R.err(base[m], T); ok = within(e); later = None
                    if not ok and (kind, level) in NEAR:
                        U = register(S, rule[m], T, True); e2 = R.err(end[m], U); later = within(e2)
                        if not later and e2[0] < 0.5 and e2[1] < 5 and drawn[m] < 2:
                            drawn[m] += 1; N = np.asarray(rule[m].normals)
                            out["paths"].append((m, kind, level, e2, [cost(P, Q, N, tree, between(end[m], U, s)) for s in np.linspace(0, 1, 21)]))
                    out["trials"].append((m, kind, level, draw, e[0], e[1], ok, later))
    return out


def summary(rows):
    res = {}
    for k in sorted({r["k"] for r in rows}):
        q = [r for r in rows if r["k"] == k]; tab = {}
        for m in ("lab", "k20"):
            t = [x for r in q for x in r["trials"] if x[0] == m]; e = np.array([r["vs_ref"][m] for r in q]); paths = [p for r in q for p in r["paths"] if p[0] == m]
            rates = {f"{a}{b:g}": float(np.mean([x[6] for x in t if x[1] == a and x[2] == b])) for a, b in dict.fromkeys((x[1], x[2]) for x in t)}
            late = [x[7] for x in t if x[7] is not None]
            ridge = [max(p[4]) / max(p[4][0], p[4][-1]) for p in paths]
            miss = np.array([x[4:6] for x in t if not x[6] and (x[1], x[2]) in NEAR]).reshape(-1, 2)
            tab[m] = dict(returned=rates, vs_ref_median_m_deg=np.median(e, 0).tolist(), near_misses=len(late), near_misses_that_return_when_run_on=int(sum(late)),
                          near_miss_median_m_deg=np.median(miss, 0).tolist() if len(miss) else None, paths=len(paths),
                          paths_with_a_ridge=int(np.sum(np.array(ridge) > 1.01)), ridge_over_higher_end_median=float(np.median(ridge)) if ridge else None)
        res[str(k)] = dict(pairs=len(q), trials_per_level=8 * len(q), **tab)
    return res


def main(out, stored, seps, every, start):
    stored = json.loads(Path(stored).read_text()); keep = [p for p in stored if p["k"] in seps]
    jobs = [(p["i"], k) for k in seps for p in [q for q in keep if q["k"] == k][start::every]]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2")), initializer=R._init) as pool:
        rows = list(pool.map(job, jobs))
    lab = {(p["i"], p["k"], *t[1:4]): (t[4], t[6]) for p in keep for t in p["trials"] if t[0] == "p2l"}
    for r in rows:
        r["against_the_lab"] = [(abs(t[4] - lab[(r["i"], r["k"], *t[1:4])][0]), t[6] == lab[(r["i"], r["k"], *t[1:4])][1]) for t in r["trials"] if t[0] == "lab"]
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(rows)); show(out, rows)


def show(out, rows, write=False):
    same = [x for r in rows for x in r["against_the_lab"]]
    known = dict(trials=len(same), median_difference_m=float(np.median([a for a, _ in same])), same_verdict=int(sum(b for _, b in same)))
    known["PASS"] = bool(known["median_difference_m"] < 1e-9 and known["same_verdict"] == known["trials"])
    res = dict(known_answer=known, separations=summary(rows)); print(json.dumps(res, indent=1))
    if write:
        res["paths"] = [(r["i"], r["k"], *p) for r in rows for p in r["paths"]]; Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv; opt = lambda n, d: a[a.index(n) + 1] if n in a else d
    if a[2] == "--merge":
        show(a[1], [r for f in a[3:] for r in json.loads(Path(f).read_text())], write=True)
    else:
        main(a[1], a[2], [int(x) for x in opt("--sep", "1,5,20").split(",")], int(opt("--every", "4")), int(opt("--start", "0")))
