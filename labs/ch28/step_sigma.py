"""Turn error over n sweeps divided by the root of n, of the stored two-pass trajectory (Chapter 28, "What error does one step have?").

    python -m labs.ch28.step_sigma OUT.json

Reads results/ch28/full/cvi-tum.txt and the reference trajectory of Keble College 04.
Known answer, checked first: the reference with every step turned by 0.1 deg about z gives 0.1 sqrt(n) deg about z.
"""
import json, sys
from pathlib import Path
import numpy as np
from recon3d import spires as SP
from recon3d.se3 import exp_so3
from labs.ch28.lost import solution

LENGTHS = (1, 10, 100, 1000)
f = solution("step_sigma")["step_sigma"]
t, X = SP.tum(Path(__file__).resolve().parents[2] / "results/ch28/full/cvi-tum.txt")
ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
G = SP.interp(ts, T, t); ok = np.isfinite(G[:, 0, 0])
X, G, clock = X[ok], G[ok], t[ok] - t[0]

# pure turns about one axis commute, so the expected value is exact for a walk that turns about z only
yaw = np.cumsum(np.random.default_rng(0).normal(0, 0.03, 2001)); made = np.tile(np.eye(4), (2, 2001, 1, 1))
for k, y in enumerate(yaw):
    made[0, k, :3, :3] = exp_so3(np.array([0, 0, y])); made[1, k, :3, :3] = exp_so3(np.array([0, 0, y + k * np.radians(0.1)]))
found = [float(f(made[1], made[0], n)[2]) for n in LENGTHS]; expected = [0.1 * n**0.5 for n in LENGTHS]
K1 = dict(PASS=bool(np.allclose(found, expected, rtol=1e-6)), found=found, expected=expected); print("known answer:", K1)
if not K1["PASS"]: sys.exit("the known answer failed")
out = dict(K1=K1)
for name, keep in (("first_230_s", clock < 230), ("whole_walk", clock < np.inf)):
    out[name] = dict(poses=int(keep.sum()), sigma_deg_xyz={n: f(X[keep], G[keep], n).round(4).tolist() for n in LENGTHS})
    out[name]["z_error_deg"] = {n: round(v[2] * n**0.5, 3) for n, v in out[name]["sigma_deg_xyz"].items()}
    print(name, out[name])
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
