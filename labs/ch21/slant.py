"""Why does the uniform part of the mixture grow when readings are taken along the beam: the slant itself, or its variation?

    python -W error -m labs.ch21.slant OUT.json

The returns of Section 21.7 (3 m square, 100 sweeps of five visits). A reading along the beam is about 1/cos times as long as
the distance perpendicular to the surface, and sigma is held at 2 cm. The mixture is fitted to the readings
    as they are; times the cosine of their own beam; times the mean cosine of all beams; times the cosine of another, random
    reading; and as they are with sigma divided by the mean cosine.
Known answers, written before the run: "as they are" repeats the page (25.6 % uniform). Made-up normal readings of 2 cm
perpendicular to the surface: below 1 % uniform with their own cosine, and above 5 % along the beam.
Reading: if the mean cosine alone brings the uniform part most of the way down to the value with the own cosine, the length of
the readings against the fixed sigma is the cause, and not that every beam has its own scale.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d.mixture import fit_mixture
from recon3d.observations import square_returns
from recon3d.tsdf import updates
from recon3d.voxels import pack

VISITS = [(1, 210), (1789, 2016), (3787, 4099), (4100, 4498), (6594, 6827)]


def shares(d, cos, cell, rng, band=0.15):
    n = np.bincount(cell); mean = float(cos.mean())
    fit = lambda x, sigma=0.02: float(1 - fit_mixture(cell, x, np.bincount(cell, x) / n, sigma=sigma)[2])
    return dict(along=fit(d), own_cosine=fit(d * cos), mean_cosine=fit(d * mean), shuffled_cosines=fit(d * rng.permutation(cos)),
                along_wider_sigma=fit(d, 0.02 / mean), mean_cos=mean, cut=float(np.mean(np.abs(d) >= band - 1e-9)))


def main(path):
    rng = np.random.default_rng(21); ids = np.concatenate([np.linspace(a, b, 60).astype(int) for a, b in VISITS])[::3]
    o, p, _ = square_returns("kb04", ids, np.array([-28.0, 6.5]), 3, pad=0)
    q = p[cKDTree(p).query(p, 30)[1]]; q -= q.mean(1, keepdims=True)
    normal = np.linalg.eigh(np.einsum("nki,nkj->nij", q, q))[1][:, :, 0]
    beam = (p - o) / np.linalg.norm(p - o, axis=1, keepdims=True); cos = np.abs(np.einsum("ij,ij->i", normal, beam))
    k, along, ray = updates(o, p); cell = np.unique(pack(k), return_inverse=True)[1].ravel()
    out = dict(returns=len(p), readings=len(along), median_angle_deg=float(np.degrees(np.arccos(np.median(cos)))), real=shares(along, cos[ray], cell, rng))
    c = np.clip(cos[ray], 0.2, 1); out["made_up"] = shares(rng.normal(0, 0.02, len(c)) / c, c, cell, rng)
    out["checks"] = dict(repeats_page=round(100 * out["real"]["along"], 1) == 25.6, made_up_own=out["made_up"]["own_cosine"] < 0.01, made_up_along=out["made_up"]["along"] > 0.05)
    Path(path).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
