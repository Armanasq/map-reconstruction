"""Chapter 40: the evidence for every pose of the two whole walks, with the least eigenvalue of Section 27.3, which the first runs did not keep.

    python -W error -m labs.ch40.evidence OUT_DIR [--smoke]        # both walks at once, two processes; --smoke: 60 sweeps from the start

Runs only the first stage, recon3d.pipeline.track, with the default settings.
Checks, written before the run:
  G1 (known answer) times, poses, residuals, overlaps and `weakest` equal the stored run (results/ch40/system/*/track.npz) to the last bit. Smoke: the
     times, and the residuals and overlaps, of the first 60 sweeps, since the level of the map comes from the last pose of a run
  G2 the least eigenvalue is between 0 and 1/3 at every pose. The trace of the 6 x 6 matrix is 2 (1 from the normals, at most 1 from the arms), so
     the mean of its six eigenvalues is at most 1/3 and the smallest cannot be larger
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from recon3d import pipeline as L, spires as SP


def one(job):
    q, out, smoke = job; s = L.Settings(sequence=q, count=60 if smoke else 0); z = L.track(s, SP.Sweeps(q), SP.imu(q), log=lambda *x: None); was = np.load(f"results/ch40/system/{q}/track.npz"); n = len(z["t"])
    same = lambda a, b: bool(np.array_equal(a, b, equal_nan=True)); e = z["evidence"]
    r = {"poses": n, "same_times": same(z["t"], was["t"][:n]), "same_evidence": same(e[:, :3], was["evidence"][:n, :3]), "same_poses": None if smoke else same(z["X"], was["X"])}
    r["G1"] = all(v for v in (r["same_times"], r["same_evidence"], r["same_poses"]) if v is not None) and (smoke or n == len(was["t"])); r["G2"] = bool(np.nanmin(e[:, 3]) >= 0 and np.nanmax(e[:, 3]) <= 1 / 3)
    r |= {name: dict(least=float(np.nanmin(c)), median=float(np.nanmedian(c)), most=float(np.nanmax(c))) for name, c in zip(("rms_m", "overlap", "weakest", "least"), e.T)}; L.write(Path(out) / f"{q}.npz", t=z["t"], evidence=e); return q, r


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        r = dict(pool.map(one, [(q, out, "--smoke" in sys.argv) for q in ("kb04", "oq01")]))
    (out / "evidence.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
