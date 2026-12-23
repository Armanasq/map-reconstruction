"""Chapter 20.4 again, with the rays sampled finely enough for the rules' own tolerances.

    SPIRES_ROOT=<dataset root> python -W error -m labs.ch20.attribution_fine RUNS_DIR OUT.json [--smoke] [--step]

obs.py looks for survey points within 2 or 3 cm of a ray by testing points every 2 and 5 cm along it, so a survey point near
the edge of the tolerance can fall between two of them. attribute(..., fine=True) tests every 0.5 and 1 cm. This script draws
the same sample as the published run and gives both tables.

Known answer, written before the first run: with the coarse samples the off-survey count, the sample size and the five causes
equal the record in results/ch20/obs/{smoke,full}/obs.json exactly. If they do not, nothing is written.
The export is read one chunk at a time and only off-survey returns are kept (under 8 GB); attribute() draws positions in that
list, so the draw does not change. The sample is attributed in parts of 100,000, each kept in RUNS_DIR/ch20/attribution_fine
when it is done; --step stops after one part, or after six chunks of the export, for a shared machine.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.pcd import read_pcd, xyz
import labs.ch16.surfaces as M
import labs.ch18.fusion as F
import labs.ch20.obs as O

PART = 100_000


def off_survey(chunks, squares, tree, work, at_most):
    """Points, origins and flags of the region's returns (duplicates removed) with no survey point within 5 cm, in the lab's order.
    Each chunk's part is kept in work; None once at_most chunks were read in this call and more are left."""
    lo = (np.array(squares).min(0) * M.TILE).astype(np.float32); hi = ((np.array(squares).max(0) + 1) * M.TILE).astype(np.float32)
    parts, read = [], 0
    for f in sorted(Path(chunks).glob("*.npz")):
        kept = work / f"off_{f.stem}.npz"
        if not kept.exists():
            if read == at_most:
                return None
            z = np.load(f); P = z["P"].astype(np.float32); flags = z["F"]; read += 1
            m = np.nonzero(np.all((P[:, :2] >= lo) & (P[:, :2] < hi), 1) & ((flags & 1) == 0))[0]; n = len(m)
            d = tree.query(P[m].astype(np.float64), distance_upper_bound=M.TAU, workers=-1)[0]; m = m[~(d < M.TAU)]
            np.savez(kept, P=P[m], O=z["O"][z["G"][m]].astype(np.float32), f=flags[m], n=n); O.log(f.stem, n, len(m))
        q = np.load(kept); parts.append((q["P"], q["O"], q["f"], int(q["n"])))
    return np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts]).astype(np.float64), np.concatenate([q[2] for q in parts]), sum(q[3] for q in parts)


def main(runs, out, smoke, step):
    tag = "smoke" if smoke else "full"; rec = json.loads((Path(__file__).parents[2] / f"results/ch20/obs/{tag}/obs.json").read_text())
    sq = rec["region"]["squares"]; lo = np.array(sq).min(0) * M.TILE - F.HALO - 1; hi = (np.array(sq).max(0) + 1) * M.TILE + F.HALO + 1
    a = read_pcd(S.tls_path("kb04")); a = a[(a["x"] >= lo[0]) & (a["x"] < hi[0]) & (a["y"] >= lo[1]) & (a["y"] < hi[1])]
    tree = cKDTree(xyz(a).astype(np.float64)); del a; O.log("survey", tree.n)
    work = Path(runs) / "ch20/attribution_fine" / tag; work.mkdir(parents=True, exist_ok=True); sample = work / "sample.npz"
    if not sample.exists():
        r = off_survey(Path(runs) / "ch20/obs" / tag / "chunks", sq, tree, work, 6 if step else -1)
        if r is None:
            return
        P, Og, f, n = r; O.log("off survey", len(P), "of", n)
        pick = np.random.default_rng(2004).choice(np.arange(len(P)), min(20_000 if smoke else 1_000_000, len(P)), replace=False)   # attribute()'s draw
        np.savez(sample, P=P[pick], O=Og[pick], f=f[pick], off=len(P), n=n)
        if step:
            return
    z = np.load(sample); P, Og, f = z["P"], z["O"], z["f"]; parts = [(name, c) for name in ("coarse", "fine") for c in range(0, len(P), PART)]
    for name, c in parts:
        file = work / f"{name}_{c}.json"
        if file.exists():
            continue
        q = slice(c, c + PART); m = len(P[q]); O.G.update(P=P[q], O=Og[q], g=np.arange(m), f=f[q], tree=tree)
        r = O.attribute(np.arange(m), np.random.default_rng(0), m, fine=name == "fine"); O.log(name, c, r["causes"])
        if r["off_survey"] != m:
            raise SystemExit("a sampled return lies within 5 cm of the survey")
        file.write_text(json.dumps(r["causes"]))
        if step:
            break
    if not all((work / f"{name}_{c}.json").exists() for name, c in parts):
        return
    res = {name: dict(off_survey=int(z["off"]), region_returns=int(z["n"]), sampled=len(P), causes={}) for name in ("coarse", "fine")}
    for name, c in parts:
        for k, v in json.loads((work / f"{name}_{c}.json").read_text()).items():
            res[name]["causes"][k] = res[name]["causes"].get(k, 0) + v
    if res["coarse"] != rec["attribution"]:
        raise SystemExit(f"the coarse table is not the published one: {res['coarse']} against {rec['attribution']}")
    res.update(reproduces_record=True, spacing_m=dict(coarse=[0.02, 0.05], fine=[0.005, 0.01]))
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], a[1], "--smoke" in sys.argv, "--step" in sys.argv)
