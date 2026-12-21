"""Chapter 28, diagnosis of the jumps: does the constant-velocity guess land outside the registration's basin?

Background (diag_jumps_replay): with the map built from reference poses, the odometry's own guess still produces sweeps with
rotation error above 2 deg from 243.8 s on (173 of 1000), and a guess at the reference pose produces none.

Rule written before the first run (H_basin).
A. Basin. In each window, every 4th sweep, reference map (warm-up of 30 reference-placed sweeps, then each sweep added
   at its reference pose), reference de-skewing; the registration starts from the reference pose turned about the
   vertical by d in {0, 1, 2, 3, 5, 8} deg (sign alternating) and, separately, shifted horizontally by s in
   {0, 10, 25, 50} cm. Success: final rotation error < 0.5 deg and position error < 10 cm. The basin radius is the
   largest tested d (and s) with success >= 90 %.
B. Guess error with a perfect history: the constant-velocity guess built from the two previous reference poses,
   compared with the reference pose of the sweep (heading and horizontal position error).
H_basin is supported if, in the jump window, the share of sweeps whose perfect-history guess error exceeds the basin
radius (heading or position) is >= 5 % and at least three times the early window's share. If it is not, the guess
is inside the basin even at the jump, and what remains is the chain's feedback: the odometry's own errors entering
its next guess and its de-skewing (H_feedback, tested next by replacing only the twist with the reference's).
"""
import os, sys, time, json
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[2]); sys.path.insert(0, ".")
os.environ.setdefault("SPIRES_ROOT", "data/spires")
import warnings; warnings.simplefilter("error")
import numpy as np
from scipy.spatial.transform import Rotation
from recon3d import spires as SP
import labs.ch28.odom as OD

OUT = Path("runs/ch28/diag_jumps"); OUT.mkdir(parents=True, exist_ok=True); OUT = OUT / "basin.json"
print(__doc__, flush=True)
ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
sw = SP.Sweeps("kb04")

def ref(t):
    return SP.interp(ts, T, np.atleast_1d(t)) @ SP.T_BASE_LIDAR

def err(X, G):
    E = np.linalg.inv(G) @ X
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(E[:3, :3]).as_rotvec()))), float(np.linalg.norm(X[:3, 3] - G[:3, 3]))

def Rz(deg):
    T4 = np.eye(4); T4[:3, :3] = Rotation.from_euler("z", deg, degrees=True).as_matrix(); return T4

D = (0, 1, 2, 3, 5, 8); S = (0.0, 0.10, 0.25, 0.50)
res = {}
for name, (a, b) in (("early 100-125 s", (1000, 1250)), ("jump 240-265 s", (2400, 2650))):
    t1 = time.time(); M = OD.Map(); succ_d = {d: [] for d in D}; succ_s = {s: [] for s in S}; guess = []; prev = []
    for i in range(a - 30, b):
        p, tau = OD.sweep_points(sw[i])
        if len(p) < 1000:
            continue
        t0 = float(np.median(tau)); G0 = ref(t0)[0]
        if not np.isfinite(G0).all():
            continue
        rel = np.linalg.inv(G0) @ ref(tau); ps = np.einsum("nij,nj->ni", rel[:, :3, :3], p) + rel[:, :3, 3]
        src = OD.voxel_down(ps, OD.VOX_S)
        if i >= a and len(prev) >= 2:
            (ta, Ga), (tb, Gb) = prev[-2], prev[-1]
            xi = OD.log6(np.linalg.inv(Ga) @ Gb) / (tb - ta); Xg = Gb @ OD.exp6(xi * (t0 - tb))
            rg, pg = err(Xg, G0); guess.append((rg, float(np.linalg.norm((Xg[:3, 3] - G0[:3, 3])[:2]))))
            if (i - a) % 4 == 0:
                for k, d in enumerate(D):
                    sgn = 1 if k % 2 == 0 else -1; X0 = G0 @ Rz(sgn * d)
                    X, _ = OD.register(src, M, X0); r_, p_ = err(X, G0); succ_d[d].append(r_ < 0.5 and p_ < 0.10)
                for k, s in enumerate(S):
                    X0 = G0.copy(); ang = 0.7 * k; X0[:3, 3] += s * np.array([np.cos(ang), np.sin(ang), 0])
                    X, _ = OD.register(src, M, X0); r_, p_ = err(X, G0); succ_s[s].append(r_ < 0.5 and p_ < 0.10)
        M.add(src @ G0[:3, :3].T + G0[:3, 3], G0[:3, 3]); prev.append((t0, G0))
    g = np.array(guess)
    rd = max([d for d in D if np.mean(succ_d[d]) >= 0.9], default=0); rs = max([s for s in S if np.mean(succ_s[s]) >= 0.9], default=0)
    out = float(np.mean((g[:, 0] > rd) | (g[:, 1] > rs)))
    res[name] = dict(success_heading={d: float(np.mean(v)) for d, v in succ_d.items()}, success_shift={s: float(np.mean(v)) for s, v in succ_s.items()},
                     radius_deg=rd, radius_m=rs, guess_heading_med=float(np.median(g[:, 0])), guess_heading_p99=float(np.percentile(g[:, 0], 99)),
                     guess_pos_med_cm=float(np.median(g[:, 1]) * 100), guess_pos_p99_cm=float(np.percentile(g[:, 1], 99) * 100), share_outside=out, n_guess=len(g), n_basin=len(succ_d[0]))
    print(f"{name}: success by heading offset " + ", ".join(f"{d} deg {np.mean(v):.0%}" for d, v in succ_d.items()) + f" (n {len(succ_d[0])})")
    print(f"{name}: success by shift " + ", ".join(f"{s * 100:.0f} cm {np.mean(v):.0%}" for s, v in succ_s.items()))
    print(f"{name}: basin radius {rd} deg, {rs * 100:.0f} cm; perfect-history guess error heading median {np.median(g[:, 0]):.3f} p99 {np.percentile(g[:, 0], 99):.3f} deg, "
          f"position median {np.median(g[:, 1]) * 100:.2f} p99 {np.percentile(g[:, 1], 99) * 100:.2f} cm; outside the basin {out:.1%} of {len(g)}, {time.time() - t1:.0f} s", flush=True)
e, j = res["early 100-125 s"]["share_outside"], res["jump 240-265 s"]["share_outside"]
print(f"H_basin: jump share {j:.1%} (needs >= 5 %), early {e:.1%} (needs jump >= 3x early) -> {'supported' if j >= 0.05 and j >= 3 * e else 'refuted'}")
with open(OUT, "w") as f:
    json.dump(res, f)
