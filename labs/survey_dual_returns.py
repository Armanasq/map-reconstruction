"""Pair returns by (ring, azimuth) within a raw kb04 scan. Criterion (before run): if dual mode, groups of size <= 2 only,
and ring-level counts <= 1200 = 2 x 600. Descriptive: share of slots with 2 returns, share of pairs |dr| > 10 cm, columns per ring."""
import os, sys, zipfile, json
import numpy as np
from recon3d.pcd import read_pcd, xyz
z = zipfile.ZipFile(os.path.join(os.path.expanduser(os.environ["SPIRES_ROOT"]), "sequences/2024-03-12-keble-college-04/raw/lidar-clouds.zip"))
names = sorted(n for n in z.namelist() if n.endswith(".pcd"))
out = []
for nm in [names[i] for i in np.linspace(50, len(names) - 50, 20).astype(int)]:
    a = read_pcd(z.read(nm)); p = xyz(a); ring = a["ring"].astype(np.int64); r = np.linalg.norm(p, axis=1); t = a["timestamp"].astype(float)
    az = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360
    o = np.lexsort((az, ring)); rg, aa, rr, tt = ring[o], az[o], r[o], t[o]
    new = np.r_[True, (rg[1:] != rg[:-1]) | (np.diff(aa) > 0.05)]; gid = np.cumsum(new) - 1; size = np.bincount(gid)
    first = np.nonzero(new)[0]; two = first[size == 2]
    dr = np.abs(rr[two + 1] - rr[two]); dt = np.abs(tt[two + 1] - tt[two]) * 1e6
    cols = np.bincount(rg[first], minlength=64)
    # column spacing per ring: median azimuth step between consecutive groups
    step = np.diff(aa[first]); step = step[(np.diff(rg[first]) == 0)]
    out.append(dict(n=len(a), groups=len(size), max_group=int(size.max()), share_slots2=float((size == 2).mean()),
                    pairs_gt10cm=float((dr > 0.10).mean()), pairs_gt2cm=float((dr > 0.02).mean()), pairs_eq=float((dr < 1e-4).mean()),
                    dt_us_med=float(np.median(dt)), cols_per_ring_max=int(cols.max()), cols_per_ring_med=float(np.median(cols)),
                    step_deg_med=float(np.median(step)), ring_max_pts=int(np.bincount(ring).max())))
k = out[0].keys(); print(json.dumps({x: [round(min(o[x] for o in out), 4), round(float(np.median([o[x] for o in out])), 4), round(max(o[x] for o in out), 4)] for x in k}, indent=0))
