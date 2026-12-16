"""Chapter 24 cause test 2: the patch planes are fitted from the same returns.

    python -W error -m labs.ch24.diag_plane RUNS_DIR [--smoke]

diag_pose.py did not support pose error between visits (the smoke region has 1,654 patch visits for 1,641 patches).
Second hypothesis: the design is mis-specified. A patch's normal and centre come from a principal-component fit of its
own returns, so the residuals y are exactly orthogonal, within each patch, to the patch's mean AND to its two in-plane
coordinates (n' C e_k = 0 for the eigenvectors e_k). rangeerr.py removes only the mean from the design columns. The
correct nuisance per patch is three parameters: offset and two tilts.
Test, written before running:
 T1 (pipeline known answer) move every return onto its fitted plane, add a range error kappa rho + b + c (1/|cos| - 1)
    plus N(0, 1.5 cm) along its own beam (kappa -0.002, b 2 cm, c 1 cm), refit the planes from the moved returns with
    the same voxel assignment, and estimate kappa and b - c twice: with offsets only (as rangeerr.py) and with offsets
    and tilts. Hypothesis supported if the offsets-only fit misses the truth by more than 3 se and the offsets-and-tilts
    fit lies within 3 se.
 T2 (real data) the offsets-and-tilts fit on the real returns, with its standard errors, reported. Also reported: the
    share of each design column's within-patch variance that the tilts remove (if close to 1, little is left to
    identify the terms).
"""
import json, sys
from pathlib import Path
import numpy as np
import labs.ch16.surfaces as M
import labs.ch20.obs as O20
import labs.ch24.rangeerr as R


def planes(P, pid, npatch):
    cnt = np.bincount(pid, minlength=npatch).astype(float); c = np.stack([np.bincount(pid, P[:, a], npatch) for a in range(3)], 1) / cnt[:, None]
    Q = P - c[pid]; C = np.zeros((npatch, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            C[:, a, b] = C[:, b, a] = np.bincount(pid, Q[:, a] * Q[:, b], npatch) / cnt
    w, v = np.linalg.eigh(C); return v[:, :, 0], c, v[:, :, 1], v[:, :, 2]


def detilt(v, pid, npatch, A):
    """Within each patch, the residual of v (n x k) after regressing on 1 and the two centred in-plane coordinates A."""
    A = A - np.stack([np.bincount(pid, A[:, j], npatch) / np.bincount(pid, minlength=npatch) for j in range(2)], 1)[pid]
    v = R.center(v, pid, npatch); G = np.zeros((npatch, 2, 2)); out = []
    for a in range(2):
        for b in range(2):
            G[:, a, b] = np.bincount(pid, A[:, a] * A[:, b], npatch)
    Gi = np.linalg.pinv(G, hermitian=True)                               # a patch left with collinear returns: projection onto their span
    for j in range(v.shape[1]):
        r = np.stack([np.bincount(pid, A[:, a] * v[:, j], npatch) for a in range(2)], 1); coef = np.einsum("pab,pb->pa", Gi, r)
        out.append(v[:, j] - (A * coef[pid]).sum(1))
    return np.stack(out, 1)


def estimate(P, O, pid, npatch, rng, nb):
    n, c, e1, e2 = planes(P, pid, npatch); d = P - O; rho = np.linalg.norm(d, axis=1); u = d / rho[:, None]
    nu = (n[pid] * u).sum(1); y = (n[pid] * (P - c[pid])).sum(1); X = np.stack([nu * rho, nu], 1)
    A = np.stack([(e1[pid] * (P - c[pid])).sum(1), (e2[pid] * (P - c[pid])).sum(1)], 1)
    b0, s0, *_ = R.fit(y, X, pid, npatch, nb, rng)
    Yt = detilt(np.c_[y, X], pid, npatch, A); b1, s1, *_ = R.fit(Yt[:, 0], Yt[:, 1:], pid, npatch, nb, rng)
    Xc = R.center(X, pid, npatch); removed = (1 - (Yt[:, 1:] ** 2).sum(0) / (Xc ** 2).sum(0)).tolist()
    return dict(offsets_only=dict(kappa=float(b0[0]), se_kappa=float(s0[0]), b_minus_c_m=float(b0[1]), se_b_minus_c_m=float(s0[1])),
                offsets_and_tilts=dict(kappa=float(b1[0]), se_kappa=float(s1[0]), b_minus_c_m=float(b1[1]), se_b_minus_c_m=float(s1[1])),
                tilt_share_of_variance=dict(kappa=removed[0], b_minus_c=removed[1]), returns=int(len(P)), patches=int(npatch)), (n, c, u, rho, nu)


def main(runs, smoke):
    tag = "smoke" if smoke else "full"; out20 = Path(runs) / "ch20/obs" / tag; rng = np.random.default_rng(2402); nb = 50 if smoke else 200
    P, Og, s = R.region_returns(runs, tag)
    pid, n, c, _ = R.patches(P); on = pid >= 0; P, Og, pid = P[on], Og[on], pid[on]
    nu = (n[pid] * (P - Og)).sum(1) / np.linalg.norm(P - Og, axis=1); use = np.abs(nu) >= R.MAXINC
    P, Og = P[use], Og[use]; pid = np.unique(pid[use], return_inverse=True)[1].ravel(); npatch = int(pid.max() + 1)   # patches left with no returns after the incidence cut are dropped
    real, (n, c, u, rho, nu) = estimate(P, Og, pid, npatch, rng, nb)
    kap, b, cc = -0.002, 0.02, 0.01; t = np.array([kap, b - cc])
    P0 = P - ((n[pid] * (P - c[pid])).sum(1))[:, None] * n[pid]       # onto the fitted plane
    r0 = np.linalg.norm(P0 - Og, axis=1); u0 = (P0 - Og) / r0[:, None]; cos = np.abs((n[pid] * u0).sum(1))
    e = kap * r0 + b + cc * (1 / cos - 1) + rng.normal(0, 0.015, len(P0)); P1 = P0 + e[:, None] * u0
    syn, _ = estimate(P1, Og, pid, npatch, rng, nb)
    miss = lambda q: bool(np.any(np.abs(np.array([q["kappa"], q["b_minus_c_m"]]) - t) > 3 * np.array([q["se_kappa"], q["se_b_minus_c_m"]])))
    T1 = dict(truth_kappa_b_minus_c=t.tolist(), synthetic=syn, offsets_only_misses=miss(syn["offsets_only"]),
              offsets_and_tilts_misses=miss(syn["offsets_and_tilts"]))
    T1["supported"] = bool(T1["offsets_only_misses"] and not T1["offsets_and_tilts_misses"])
    out = dict(T1=T1, T2_real=real)
    Path(runs, "ch24/rangeerr", tag).mkdir(parents=True, exist_ok=True)
    Path(runs, "ch24/rangeerr", tag, "diag_plane.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--smoke" in sys.argv)
