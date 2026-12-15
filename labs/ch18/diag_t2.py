"""Cause tests for T3 and T2 of fusion.py: the tiles the noisy plane reaches, and the plane error with and without range noise
(if the error stays without noise, it comes from the distance rule, not from the noise)."""
import numpy as np, labs.ch18.fusion as F, labs.ch15.accumulate as A
rng = np.random.default_rng(1); o, p = F.plane(rng)
tk = np.floor(p[:, :2] / 2.0).astype(np.int64); u, c = np.unique(tk, axis=0, return_counts=True)
print("T3 cause: tiles of the noisy plane", [(tuple(a), int(b)) for a, b in zip(u, c)])
def z_err(o, p, kind, trunc=F.TRUNC):
    F_TR = F.TRUNC; F.TRUNC = trunc
    key, D, W, _ = F.fuse(o, p, kind); Vt, Ft = F.mesh(key, D, W, np.array([-40, -40]), np.array([40, 40]), trunc=trunc)
    F.TRUNC = F_TR; z = Vt[np.unique(Ft), 2]; m = np.all(np.abs(Vt[np.unique(Ft), :2]) < 1.5, 1); e = z[m] - 0.013
    return round(1e3 * float(np.median(np.abs(e))), 3), round(1e3 * float(np.median(e)), 3), int(np.median(W))
for sig in (0.0, 0.01):
    rng = np.random.default_rng(1); o, p = F.plane(rng, sigma=sig)
    for kind in F.KINDS:
        print("sigma", sig, kind, "median|e| mm, median e mm, median W:", z_err(o, p, kind))
