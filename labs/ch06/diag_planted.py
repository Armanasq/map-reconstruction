"""Chapter 6: why M0 of labs/ch06/noise_copies.py failed in the smoke run. Is the fit biased, or the sample too small?

    python -m labs.ch06.diag_planted CH01_RUN LABELS OUT_DIR

The smoke run (20 sweeps) planted 1.2 cm along the beam and 0.35 cm across the surface and got back 1.17, 1.17, 1.16 and
0.36 cm, where 5 % was allowed. (The fourth range band had no bins at all, and M0 now judges only bands that have one.)
Test, rule written before the run: plant the same noise 40 times with new draws on the same 20 sweeps, with new unit noise
for the correction each time. H_small: the mean over the draws lies within 1 % of the planted values for the beam and 3 % for the
roughness, and the single result of the smoke run within three standard deviations of the draws. H_bias: the mean is off
by more. Then the method and not the sample is at fault.
"""
import json, sys
from pathlib import Path
import numpy as np
from recon3d import spires
from labs.ch06.noise_copies import Bins, centre, collect, fit, groups

out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); n = len(spires.Sweeps("kb04"))
c, *_ = collect(Path(sys.argv[1]), sys.argv[2], np.linspace(300, n - 300, 20).astype(int)); one = ~c["copy"]; c = {k: v[one] for k, v in c.items()}
gB = groups(c["cell"]); ok = gB[1][gB[2]] >= 10; g = np.random.default_rng(11); m = len(c["r"]); P = []
for _ in range(40):
    B = Bins(c, ok, [centre(g.normal(0, 1, m), gB)], c["sweep"] // 2)
    v = g.normal(0, 0.03, len(gB[1]))[gB[2]] + 0.012 * c["cos"] * g.normal(0, 1, m) + 0.0035 * g.normal(0, 1, m)
    P.append(np.abs(fit("rough", B.spread(B.hist(centre(v, gB)), np.ones(B.nb)), B.band, B.ci, B.r))[[0, 1, 2, 4]])
P = np.array(P); mean, sd = P.mean(0), P.std(0, ddof=1); was = np.array([1.1743, 1.1656, 1.1585, 0.3646]); true = np.array([1.2, 1.2, 1.2, 0.35])
res = dict(mean=mean.tolist(), sd=sd.tolist(), off=(mean / true - 1).tolist(), smoke_z=((was - mean) / sd).tolist())
res["H_small"] = bool((np.abs(mean / true - 1) <= [0.01, 0.01, 0.01, 0.03]).all() and (np.abs(was - mean) <= 3 * sd).all())
(out / "diag_planted.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
