"""Fifth cause test for F1 of refine.py: is the truth it is judged by the truth?

    WORKERS=n python -W error -m labs.ch31.diag_f1e OUT_JSON MESH_NPZ [START_S] [--smoke]

F1 injects errors into the reference trajectory and asks the refinement to bring the poses back to it. The reference has errors of its
own (1 to 2 cm by the dataset paper), and diag_f1d.py found that the refinement leaves it. Two readings: the refinement is biased, or the
reference is not where the walls agree best. Here the scene is built so that the truth is exact: every return of the same 602 sweeps is
cast again with its own direction and time from the reference trajectory, taken as the true motion, into a mesh this course made
(Chapter 19, 5 cm), and gets Gaussian range noise of 1.2 cm (Chapter 6). Returns that miss the mesh are dropped. Then refine.py runs unchanged, from the
true poses with F1's injected errors, and from the true poses.

Rule, written before running: H_reference ("F1 failed because the reference is not the truth") is supported if F1's own criterion holds here (median
position and rotation error at most half the injected) and the start at the truth stays within 0.5 cm; H_biased is supported if the start at the truth
moves away by 1.5 cm or more, as it did on real data (4.38 cm). Anything else: undecided. F1 itself keeps its verdict.
SMOKE: 140 sweeps (14 s, so that both maps have sweeps): runs the code, decides nothing.
"""
import json, os, sys
from pathlib import Path
import numpy as np
import open3d as o3d
from labs.ch28 import odom as O
from labs.ch31 import refine as RF
from recon3d import spires as SP


class Cast(dict):
    """Stands in for Sweeps: index -> (points, times), made by casting."""


def world(mesh, t0, t1, still=False, gyro=False):
    """Synthetic sweeps of the walk from t0 to t1 s after the start: pose times, true LiDAR poses, sweep ids, sweeps, share of lost rays.
    still: the sensor stands at the pose of the sweep while the sweep is taken, so that nothing needs de-skewing."""
    ref = SP.tum(SP.seq_dir(RF.KEY) / "processed/trajectory/gt-tum.txt"); sw = SP.Sweeps(RF.KEY)
    ok = np.nonzero(np.isfinite(SP.interp(ref[0], ref[1], sw.t + 0.1)[:, 0, 0]) & np.isfinite(SP.interp(ref[0], ref[1], sw.t)[:, 0, 0]))[0]
    tb = sw.t[ok] + 0.05; tb = tb[(tb >= tb[0] + t0) & (tb < tb[0] + t1)]; Xs = SP.interp(ref[0], ref[1], tb) @ SP.T_BASE_LIDAR; sid = np.searchsorted(sw.t, tb, "right") - 1
    z = np.load(mesh); V, F = z["V"] if "V" in z.files else z[z.files[0]], z["F"] if "F" in z.files else z[z.files[1]]
    mid = Xs[:, :3, 3].mean(0); near = (np.abs(V - mid) < 70).all(1); F = F[near[F].all(1)]; scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor((V - mid).astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32))); rng = np.random.default_rng(3115); made = Cast(); lost = []
    real = O.sweep_points
    for i in sid:
        p, tau = real(sw[int(i)]); tau = np.full(len(tau), tb[len(made)]) if still else tau; G = SP.interp(ref[0], ref[1], tau) @ SP.T_BASE_LIDAR; k = np.isfinite(G[:, 0, 0]); p, tau, G = p[k], tau[k], G[k]
        u = p / np.linalg.norm(p, axis=1)[:, None]; w = np.einsum("nij,nj->ni", G[:, :3, :3], u); o = G[:, :3, 3] - mid
        r = scene.cast_rays(o3d.core.Tensor(np.c_[o, w].astype(np.float32)))["t_hit"].numpy().astype(float); h = np.isfinite(r) & (r > 1) & (r < 60); lost.append(1 - h.mean())
        made[int(i)] = (u[h] * (r[h] + rng.normal(0, 0.012, h.sum()))[:, None], tau[h])
    if RF.GYRO or gyro:                                                            # the gyroscope this motion would give: 400 Hz, white noise of the data sheet, no bias
        from scipy.spatial.transform import Rotation
        from labs.ch29.lio import imu_noise
        tg = np.arange(tb[0] - 0.3, tb[-1] + 0.3, 1 / 400); R = (SP.interp(ref[0], ref[1], tg) @ SP.T_BASE_LIDAR)[:, :3, :3]; f = np.isfinite(R[:, 0, 0]); tg, R = tg[f], R[f]
        w = Rotation.from_matrix(np.einsum("nji,njk->nik", R[:-1], R[1:])).as_rotvec() * 400; w = np.r_[w[:1], 0.5 * (w[1:] + w[:-1]), w[-1:]] + rng.normal(0, imu_noise()[0] * 20, (len(tg), 3)); RF._G["gyro"] = RF.integrate(tg, w)
    return tb, Xs, sid, made, float(np.mean(lost))


def main(out, mesh, smoke, t0=100):
    tb, Xs, sid, made, lost = world(mesh, t0, t0 + (14 if smoke else 60)); real = O.sweep_points
    O.sweep_points = lambda a: a                                                   # refine.py reads its sweeps through these two
    RF.SP.Sweeps, keep = (lambda key: made), RF.SP.Sweeps; RF._G["sw"] = made; res = dict(sweeps=len(tb), rays_without_hit=lost)
    try:
        for name, X0 in (("from_injected", RF.inject(Xs)), ("from_truth", Xs.copy())):
            Xr, rounds = RF.refine(tb, X0, sid); b, a = RF.pose_errors(Xs, X0), RF.pose_errors(Xs, Xr); res[name] = dict(before_m=b[0], before_deg=b[1], after_m=a[0], after_deg=a[1], steps_m=[r["median_step_m"] for r in rounds]); print(name, res[name], flush=True)
    finally:
        RF.SP.Sweeps, O.sweep_points = keep, real
    f, t = res["from_injected"], res["from_truth"]; res["F1_on_exact_truth"] = bool(f["after_m"] <= f["before_m"] / 2 and f["after_deg"] <= f["before_deg"] / 2)
    res["verdict"] = "smoke" if smoke else "H_reference" if res["F1_on_exact_truth"] and t["after_m"] <= 0.005 else "H_biased" if t["after_m"] >= 0.015 else "undecided"
    Path(out).write_text(json.dumps(res, indent=1)); print({k: v for k, v in res.items() if not isinstance(v, dict)})


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; main(a[0], a[1], "--smoke" in sys.argv, float(a[2]) if len(a) > 2 else 100)
