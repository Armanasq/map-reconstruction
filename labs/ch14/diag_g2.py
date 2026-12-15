"""Diagnostic for the Chapter 14 smoke failure of G2 (time of a firing slot modelled from its azimuth).

    SPIRES_ROOT=<dataset root> python -m labs.ch14.diag_g2 OUT_DIR

On sweeps 1000, 3000, 5000 and 6000 of Keble College 04, tests four suspected causes in turn and writes diag_g2.json:
  direction  the sign of d(azimuth)/dt over the first tenth of the sweep
  rings      the median time offset of each ring against one straight line of time on azimuth travel
  rate       the median residual of the earliest return per slot, by 10 ms of sweep, after ring offsets
  stamps     the stamps of 12 consecutive returns of ring 10 near 200 deg of azimuth (sweep 3000)
"""
import json, sys
from pathlib import Path
import numpy as np
from recon3d import spires as S
from recon3d.pcd import xyz


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); sw = S.Sweeps("kb04"); res = {}
    for i in (1000, 3000, 5000, 6000):
        a = sw[i]; p = xyz(a).astype(float); t = a["timestamp"].astype(float); ring = a["ring"].astype(int)
        az = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360; o = np.argsort(t); n = len(t)
        e = o[: n // 10]; slope = np.polyfit(t[e] - t[e][0], np.degrees(np.unwrap(np.radians(az[e]))), 1)[0]
        a0 = np.degrees(np.angle(np.exp(1j * np.radians(az[o[: n // 200]])).mean())) % 360
        u = (a0 - az) % 360; tau = t - t.min(); P = np.ptp(t)
        u = np.where((u > 270) & (tau < P / 4), u - 360, np.where((u < 90) & (tau > 3 * P / 4), u + 360, u))
        k1, k0 = np.polyfit(u, tau, 1); r1 = tau - (k0 + k1 * u)
        off = np.array([np.median(r1[ring == k]) if (ring == k).any() else np.nan for k in range(64)])
        z = np.zeros(64, complex); np.add.at(z, ring, np.exp(2j * np.pi * az / 0.6)); ph = (np.angle(z) / (2 * np.pi) * 0.6) % 0.6
        col = np.round((az - ph[ring]) / 0.6).astype(int) % 600; slot = ring * 600 + col
        oe = np.lexsort((t, slot)); f = oe[np.r_[True, slot[oe][1:] != slot[oe][:-1]]]
        r2 = r1[f] - off[ring[f]]
        bins = [float(np.median(r2[(tau[f] >= b / 1e3) & (tau[f] < (b + 10) / 1e3)]) * 1e3) for b in range(0, 100, 10)]
        res[str(i)] = dict(azimuth_rate_deg_s=float(slope), ring_offset_ms=[float(np.nanmin(off) * 1e3), float(np.nanmax(off) * 1e3)],
                           line_residual_ms=dict(median=float(np.median(np.abs(r1)) * 1e3), p99=float(np.percentile(np.abs(r1), 99) * 1e3)),
                           after_ring_offsets_by_10ms=bins)
    a = sw[3000]; p = xyz(a).astype(float); t = a["timestamp"].astype(float); ring = a["ring"].astype(int)
    az = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360; m = (ring == 10) & (az > 200) & (az < 203.7)
    k = np.argsort(-az[m])[:12]
    res["stamps_ring10_sweep3000"] = [dict(azimuth_deg=round(float(az[m][j]), 3), t_ms=round(float((t[m][j] - t.min()) * 1e3), 4)) for j in k]
    (out / "diag_g2.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
