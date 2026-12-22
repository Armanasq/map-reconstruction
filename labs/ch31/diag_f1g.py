"""Chapter 31: which parts of the refinement make it leave the true poses? Exact-truth scene of diag_f1e.py, one setting changed at a time.

    WORKERS=n python -W error -m labs.ch31.diag_f1g OUT_JSON MESH_NPZ [T0 T1]        (default 100 to 128 s after the start, 280 sweeps)

All variants start at the true poses; the measure is the median distance and angle from them after three rounds. A development run: it
chooses settings, on synthetic data only. The settings then go to diag_f1e.py on a stretch of the walk not used here (CH31_FIXED=1).
With "still" as last argument the sensor does not move during a sweep. Rule, written before that run: if the best variant's error falls below
0.5 cm there, what is left with motion comes from de-skewing with a constant twist; if it stays above 1 cm, from the registration itself.
"""
import json, os, sys
from pathlib import Path
from labs.ch28 import odom as O
from labs.ch31 import diag_f1e as E, refine as RF

BASE = dict(AT_POSE=False, CENTRAL=False, TUKEY=0.0, MAXC=0.3, VOX_SRC=0.25, VOX_MAP=0.1, SPLINE=False, GYRO=False, ROUNDS=3)
STEPS = [("published", {}), ("de-skew to the pose time", dict(AT_POSE=True)), ("+ twist from both neighbours", dict(CENTRAL=True)), ("+ source voxels 0.10 m", dict(VOX_SRC=0.10)),
         ("+ map voxels 0.05 m", dict(VOX_MAP=0.05)), ("+ Tukey loss, 5 cm", dict(TUKEY=0.05)), ("+ spline through nine poses", dict(SPLINE=True)), ("gyroscope in place of the spline", dict(SPLINE=False, GYRO=True)), ("+ five rounds", dict(ROUNDS=5))]
if os.environ.get("CH31_LAST"):
    STEPS = [("all but the spline", {k: v for _, c in STEPS[:6] for k, v in c.items()})] + STEPS[7:]


def main(out, mesh, t0=100, t1=128, still=""):
    tb, Xs, sid, made, lost = E.world(mesh, float(t0), float(t1), still == "still", gyro=True); real, keep = O.sweep_points, RF.SP.Sweeps; O.sweep_points = lambda a: a; RF.SP.Sweeps = lambda key: made; RF._G["sw"] = made
    now, res = dict(BASE), []
    try:
        for name, change in STEPS:
            now.update(change)
            for k, v in now.items():
                setattr(RF, k, v)
            Xr, rounds = RF.refine(tb, Xs.copy(), sid, log=lambda *a, **k: None); e = RF.pose_errors(Xs, Xr)
            res.append(dict(name=name, **now, after_m=e[0], after_deg=e[1], steps_m=[r["median_step_m"] for r in rounds])); print(f"{name:32s} {100 * e[0]:5.2f} cm {e[1]:.3f} deg   steps (cm)", [round(100 * r["median_step_m"], 2) for r in rounds], flush=True)
    finally:
        O.sweep_points, RF.SP.Sweeps = real, keep
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
