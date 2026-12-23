"""Chapter 39, after the runs of site.py: what "missed", "closes" and "from the reference" measure.

    python -W error -m labs.ch39.placement RUN_DIR OUT_DIR [--smoke]

RUN_DIR is the run of `site --all-clouds` (its site.json and frontier.npy), with --smoke for the run on every 10th cloud. The
walks are read and registered again, because that run did not store its transforms. The survey and the reference
trajectories are read to evaluate only.
 1 Coverage or placement. Recall counts a survey point as missed if no voxel centre lies within 10 cm. The walks are bent and
   displaced by about as much, so a surface that was mapped in a slightly wrong place counts as missed too. Here: recall at
   10, 20, 30 and 50 cm for each walk and the merged map, and the frontier judged on the points without a voxel within 30 cm.
 2 Closure. The translation of T_ca T_bc T_ab is read at the origin of the walk the cycle starts from, and a small rotation
   moves other places by other amounts. Started from b the cycle is T_ab (T_ca T_bc T_ab) T_ab^-1, the same motion seen from
   b, so its displacement at one and the same place does not depend on the start. Here: the RMS displacement over the
   positions of all three walks, and the origin value from each start.
 3 Uncertainty of the reference transforms. Each walk's rigid fit to its reference is repeated on blocks of 60 s drawn with
   replacement (500 draws, both walks of a pair on their own), and the spread of the transform of the pair is taken where the
   distance itself is taken, at the origin of the source walk.
Checks, written before the first run of this program. A review had measured 1 on the full map, and 2 and 3 on every 10th
cloud, so the outcome of K4 was expected.
 R1 (record) the pairs' distances and the cycles repeat site.json within 0.1 mm, the recalls at 10 cm within 1e-6, and the number
    of missed points exactly
 R2 (hand calculation) a turn of 0.3 deg about the origin displaces a ring of 40 m radius by 2 x 40 m x sin(0.15 deg); and the
    displacement of each cycle over the three walks' positions is the same from every start within 5 mm
 K4 every cycle displaces the walks' positions by at most 0.2 m RMS (the 0.2 m of site.py's prediction, which stays as it is)
 K5 at least half of the survey points without a voxel within 30 cm lie within 5 m of a frontier cell (as site.py asked for
    all missed points)
Peak memory about 3 GB with WORKERS=2.
"""
import json, os, sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from labs.ch28 import odom as O
from labs.ch39 import site as C
from recon3d import spires as SP
from recon3d.runrec import RunRecord

inv, REACH = np.linalg.inv, (0.1, 0.2, 0.3, 0.5)


def move(T, p):
    return p @ T[:3, :3].T + T[:3, 3]


def rms(d):
    return float(np.sqrt((d ** 2).sum(1).mean()))


def displaced(T, p):
    """RMS distance (m) by which T moves the points p."""
    return rms(move(T, p) - p)


def degrees(T):
    return float(np.degrees(Rotation.from_matrix(T[:3, :3]).magnitude()))


def reference_draws(key, n, g):
    """The rigid fit of a walk's VILENS trajectory onto its reference, on n draws of its blocks of 60 s; the number of blocks."""
    d = SP.seq_dir(key) / "processed/trajectory"; t, V = SP.tum(d / "vilens-slam-tum.txt"); G = SP.interp(*SP.tum(d / "gt-tum.txt"), t); ok = np.isfinite(G[:, 0, 0])
    t, G, V = t[ok], G[ok, :3, 3], V[ok, :3, 3]; b = np.floor((t - t[0]) / 60).astype(int); rows = [np.flatnonzero(b == x) for x in np.unique(b)]; out = np.tile(np.eye(4), (n, 1, 1))
    for k in range(n):
        i = np.concatenate([rows[j] for j in g.integers(0, len(rows), len(rows))]); out[k, :3, :3], out[k, :3, 3] = O.umeyama(G[i], V[i])
    return out, len(rows)


def nearest_voxel(survey, keys, reach=0.5, step=20.0):
    """Distance from each survey point to the nearest voxel centre, infinite beyond `reach`; in slabs of x, to need less memory."""
    out, slab, x = np.full(len(survey), np.inf), np.floor(survey[:, 0] / step), (C.unpack(keys)[:, 0] + .5) * C.VOX
    for u in np.unique(slab):
        s, m = slab == u, (x > u * step - reach - .1) & (x < (u + 1) * step + reach + .1)
        if m.any():
            out[s] = cKDTree(C.centres(keys[m])).query(survey[s], distance_upper_bound=reach, workers=C.W)[0]
    return out


def main(run, out, smoke):
    C.ALL_CLOUDS = True; run, out = Path(run), Path(out); out.mkdir(parents=True, exist_ok=True); rec = json.loads((run / "site.json").read_text()); g = np.random.default_rng(39)
    cfg = dict(every=10 if smoke else 1, smoke=smoke, reach=REACH, block_s=60, draws=500); assert rec["config"]["every"] == cfg["every"] and rec["config"]["all_clouds"]
    with RunRecord(out, cfg, [run / "site.json", run / "frontier.npy"]):
        res = dict(config=cfg); keys = {}
        for k in C.KEYS:
            f = out / f"voxels_{k}.npy"
            if not f.exists():
                np.save(f, C.session(k, cfg["every"])["keys"])
            keys[k] = np.load(f); C.log(k, len(keys[k]))
        # registrations, again
        T, A = {}, {k: C.ref_frame(k)[0] for k in C.KEYS}; path = {k: SP.tum(SP.seq_dir(k) / "processed/trajectory/vilens-slam-tum.txt")[1][:, :3, 3] for k in C.KEYS}
        for a, b in combinations(C.KEYS, 2):
            T[a, b] = np.asarray(C.align(C.centres(keys[a]), C.centres(keys[b]))[0]); T[b, a] = inv(T[a, b]); C.log(a, b)
        # 3 pairs
        draws = {k: reference_draws(k, cfg["draws"], g) for k in C.KEYS}; res["pairs"] = {}
        for a, b in combinations(C.KEYS, 2):
            true = inv(A[b]) @ A[a]; E = inv(true) @ T[a, b]; D = inv(true) @ np.linalg.inv(draws[b][0]) @ draws[a][0]; off, sd = float(np.linalg.norm(E[:3, 3])), rms(D[:, :3, 3])
            res["pairs"][f"{a}>{b}"] = dict(transform=T[a, b].tolist(), t_m=off, r_deg=degrees(E), over_path_m=displaced(E, path[a]), reference_sd_m=sd, ratio=off / sd,
                                            reference_sd_deg=float(np.sqrt(np.mean([degrees(d) ** 2 for d in D]))), blocks=[draws[a][1], draws[b][1]])
        # 2 cycles
        res["cycles"] = {}
        for three in combinations(C.KEYS, 3):
            starts = {}
            for i in range(3):
                a, b, c = three[i:] + three[:i]; Q = T[c, a] @ T[b, c] @ T[a, b]
                starts[a] = dict(origin_m=float(np.linalg.norm(Q[:3, 3])), own_path_m=displaced(Q, path[a]), walks_m=displaced(Q, np.concatenate([path[a], move(T[b, a], path[b]), move(T[c, a], path[c])])), r_deg=degrees(Q))
            res["cycles"]["-".join(three)] = dict(starts=starts, walks_m=max(s["walks_m"] for s in starts.values()))
        ring = np.linspace(0, 2 * np.pi, 100, endpoint=False); turn = np.eye(4); turn[:3, :3] = Rotation.from_euler("z", .3, degrees=True).as_matrix()
        hand = abs(displaced(turn, 40 * np.c_[np.cos(ring), np.sin(ring), 0 * ring]) - 80 * np.sin(np.radians(.15))); spread = max(np.ptp([s["walks_m"] for s in c["starts"].values()]) for c in res["cycles"].values())
        res["R2"] = dict(ring_error_m=float(hand), spread_over_starts_m=float(spread), PASS=bool(hand < 1e-9 and spread <= .005))
        res["K4"] = dict(limit_m=.2, walks_m={k: v["walks_m"] for k, v in res["cycles"].items()}, PASS=bool(all(v["walks_m"] <= .2 for v in res["cycles"].values())))
        # 1 coverage
        Tm = {C.HUB: np.eye(4)}
        for e in rec["tree"]:
            b, a = e.split(">"); Tm[b] = Tm[a] @ T[b, a]
        res["merge"] = {k: v.tolist() for k, v in Tm.items()}; G = C.survey_10cm(inv(A[C.HUB])); C.log("survey", len(G)); moved = {k: C.transform_keys(keys[k], Tm[k]) for k in C.KEYS}; del keys
        res["recall"] = {}
        for name in (*C.KEYS, "merged"):
            d = nearest_voxel(G, moved[name] if name in moved else np.unique(np.concatenate(list(moved.values())))); res["recall"][name] = {str(r): float((d < r).mean()) for r in REACH}; C.log(name, res["recall"][name])
        fr = np.load(run / "frontier.npy")[:, :2]; near, far = d >= .1, d >= .3; reach5 = cKDTree(fr).query(G[:, :2])[0] <= 5; high = G[:, 2] > 5
        part = lambda s: dict(points=int(s.sum()), within_5m_of_frontier=float(reach5[s].mean()), above_5m=float(high[s].mean()))
        res["missed"] = dict(at_10cm=part(near), no_voxel_within_30cm=part(far), with_voxel_within_30cm=float((d[near] < .3).mean()), with_voxel_within_30cm_below_5m=float((d[near & ~high] < .3).mean()))
        res["K5"] = dict(share=res["missed"]["no_voxel_within_30cm"]["within_5m_of_frontier"], limit=.5, PASS=bool(reach5[far].mean() >= .5))
        gap = dict(pairs_m=max(abs(v["t_m"] - rec["pairs"][k]["t_m"]) for k, v in res["pairs"].items()), cycles_m=max(abs(v["starts"][k.split("-")[0]]["origin_m"] - rec["cycles"][k]["t_m"]) for k, v in res["cycles"].items()),
                   recall=max(abs(v["0.1"] - rec["recall_10cm"][k]) for k, v in res["recall"].items()), missed=int(near.sum()) - rec["frontier"]["missed_survey"], frontier=abs(res["missed"]["at_10cm"]["within_5m_of_frontier"] - rec["frontier"]["missed_within_5m"]))
        res["R1"] = dict(**gap, PASS=bool(gap["pairs_m"] < 1e-4 and gap["cycles_m"] < 1e-4 and gap["recall"] < 1e-6 and gap["missed"] == 0 and gap["frontier"] < 1e-6))
        np.savez_compressed(out / "missed.npz", points=G[near].astype(np.float32), to_voxel=d[near].astype(np.float32))
        (out / "placement.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "merge"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--smoke" in sys.argv)
