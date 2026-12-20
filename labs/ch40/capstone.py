"""Chapter 40 capstone: how far the course's pipeline gets from raw data, on Keble College and on a second site.

    python -W error -m labs.ch40.capstone OUT_DIR SITE:LIO_TUM:LOOPS_DIR [SITE:LIO_TUM:LOOPS_DIR ...]

LIO_TUM is the odometry's trajectory file; its run record is found next to it as run_<name>.json or <name>/run.json.

The pipeline, the same settings at both sites (only the sequence name changes):
 1 LiDAR-inertial odometry from the raw LiDAR and IMU (Chapter 29, variant 'lio')
 2 loop closure and pose-graph optimisation of its keyframes (Chapter 30, GNC)
 3 a 10 cm point map from every 5th sweep, de-skewed with the estimated motion (Chapter 30's map_scores)
Each stage is evaluated against the site's survey: the trajectory by its ATE against the reference, the map by
precision against the whole survey and recall against the survey within 15 m of the path, at 5 and 10 cm, after one
rigid alignment of the estimated trajectory onto the reference (evaluation only). The upper bound is the same map
built with the reference trajectory at the same pose times. The loss of each stage is its difference from the stage
before it.
Second site: Observatory Quarter 01 (raw LiDAR and IMU; its IMU file was downloaded for this chapter). Keble
College 04's colour (Chapter 37) and mesh (Chapter 19) stages need the cameras and the reference-pose export, which
the second site does not have here; they are reported for Keble only, from their own chapters.

Checks, written before the first run:
 K1 (known answer) map_scores given the reference trajectory itself: the alignment it fits is the identity (rotation
    within 1e-9 deg, translation within 1e-9 m)
 K2 (provenance) the settings recorded by the odometry and loop-closure runs are identical at both sites except for
    the sequence and the file names (read before the first run: the recorded keys seq, traj, and first/n, the
    sequence's own sweep range, are left out of the comparison; everything else is compared)
Predictions, not checks: at Observatory Quarter the LiDAR-inertial ATE is below 1 % of the path length; at both sites
loop closure does not lower map precision at 10 cm; the map from estimated poses loses less than 0.1 of precision at
10 cm against the reference-pose map.
"""
import json, sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from labs.ch28 import odom as O
from labs.ch30 import loops as LP
from recon3d import spires as SP
from recon3d.pcd import read_pcd, xyz
from recon3d.runrec import RunRecord


def site(key, lio_tum, loops_dir):
    loops_dir = Path(loops_dir)
    ref = SP.tum(SP.seq_dir(key) / "processed/trajectory/gt-tum.txt"); sw = SP.Sweeps(key)
    tb, Tb = SP.tum(lio_tum); sid = np.searchsorted(sw.t, tb, "right") - 1
    G = SP.interp(ref[0], ref[1], tb); ok = np.isfinite(G[:, 0, 0]) & (sid >= 0); tb, G, sid = tb[ok], G[ok], sid[ok]
    Rk, tk = O.umeyama(G[:, :3, 3], G[:, :3, 3]); k1 = dict(r_deg=float(np.degrees(np.linalg.norm(Rotation.from_matrix(Rk).as_rotvec()))), t_m=float(np.linalg.norm(tk)))
    survey = xyz(read_pcd(SP.tls_path(key))).astype(np.float64); near = survey[cKDTree(G[:, :3, 3]).query(survey, distance_upper_bound=15.0, workers=-1)[0] < 15.0]
    near = O.voxel_down(near, 0.1); upper = LP.map_scores(sw, sid, tb, G @ SP.T_BASE_LIDAR, ref, survey, near)
    L = json.loads((loops_dir / "loops.json").read_text()); path = O.score(tb, G, ref)["path_m"]
    stages = dict(reference=dict(ate_m=0.0, **upper), odometry=dict(ate_m=L["scores"]["odometry"]["ate_m"], **L["map"]["odometry"]),
                  loop_closure=dict(ate_m=L["scores"]["gnc"]["ate_m"], **L["map"]["gnc"]))
    names = list(stages); loss = {}
    for a, b in zip(names[:-1], names[1:]):
        loss[f"{a}->{b}"] = {m: stages[b][m] - stages[a][m] for m in stages[a] if m.startswith(("precision", "recall"))}
    return dict(path_m=path, ate_pct_of_path={k: 100 * v["ate_m"] / path for k, v in stages.items()}, stages=stages, loss=loss,
                K1=dict(**k1, PASS=bool(k1["r_deg"] <= 1e-9 and k1["t_m"] <= 1e-9)))


def run_record(tum):
    tum = Path(tum); name = tum.name[:-len("-tum.txt")]
    for c in (tum.parent / f"run_{name}.json", tum.parent / name / "run.json", tum.parent / "run.json"):
        if c.exists():
            return c
    raise FileNotFoundError(f"no run record next to {tum}")


def settings(run_json):
    c = dict(json.loads(Path(run_json).read_text())["config"]["values"])
    for k in ("traj", "seq", "first", "n"):
        c.pop(k, None)
    return c


def main(out, specs):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); res = {}
    sites = [s.split(":") for s in specs]
    with RunRecord(out, dict(sites=[s[0] for s in sites]), [SP.seq_dir(s[0]) / "processed/trajectory/gt-tum.txt" for s in sites]):
        for key, lio_dir, loops_dir in sites:
            res[key] = site(key, lio_dir, loops_dir); print(key, json.dumps(res[key])[:900], flush=True)
        cfgs = [(settings(run_record(l)), settings(Path(p) / "run.json")) for _, l, p in sites]
        res["settings"] = {k: dict(lio=c[0], loops=c[1]) for (k, *_), c in zip(sites, cfgs)}
        res["K2"] = dict(lio_settings_equal=all(c[0] == cfgs[0][0] for c in cfgs), loops_settings_equal=all(c[1] == cfgs[0][1] for c in cfgs))
        res["K2"]["PASS"] = bool(res["K2"]["lio_settings_equal"] and res["K2"]["loops_settings_equal"])
        res["PASS"] = bool(res["K2"]["PASS"] and all(res[k]["K1"]["PASS"] for k, *_ in sites))
        (out / "capstone.json").write_text(json.dumps(res, indent=1)); print("K2", res["K2"], "PASS", res["PASS"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
