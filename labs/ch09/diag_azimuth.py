"""Chapter 9: do the recorded azimuths account for the head turning while the 64 lasers fire one after another?

    python -W error -m labs.ch09.diag_azimuth DESIGN_CSV OUT_JSON

DESIGN_CSV: channel, elevation, azimuth of the PandarQT, the manufacturer's PandarQT.csv (published with its ROS driver).
Channel n fires dt(n) after the round starts, up to 134 us, in which the head turns by w dt = 0.48 deg. For each ring a line
azimuth = c_k + w t is fitted to the raw returns of a sweep. If azimuths are given at the time of the firing, c_k - c_0 is the
design angle H_k - H_0 of the laser; if the turning within a round was ignored, it is H_k - H_0 - w (dt_k - dt_0).

Rule, written before running: fit (c_k - c_0) - s (H_k - H_0) = a - q w dt_k over the rings, s = +-1 the sense of the design
angles (the one with the smaller residual). Ignored if q is in 0.7 to 1.3, accounted for if |q| < 0.3, else undecided.
History: the first version fitted a rate per ring. Rings that see mostly sky have few returns, their unwrapped azimuths jumped and the
residual was 3.5 deg, so it could not answer. The second version used one rate per sweep (q = 0.79 +- 0.08) but its residuals were flat over the lower 45 lasers and rose at the
top, not a line: a 1 % error of the rate moves rings that see only part of the turn. Now returns are compared within their own
firing round, where no rate is needed. The model is then az = head(round) + H_k - w dt_k q' with the opposite sense: a driver that accounts for
the turning adds w dt_k to the azimuth of laser k, one that ignores it adds nothing. The rule for q is unchanged (q = 1: ignored).
Result: q = 0.89 +- 0.08, "ignored" by the rule, and not believed: the residuals step at every 16th laser and curve at the top, so the line is
the wrong model, and the table is that of the PandarQT, which may not be this unit's. diag_map.py decides against it.
"""
import json, sys
from pathlib import Path
import numpy as np
from labs.ch06.firing import DT, ELEV
from recon3d import spires as SP
from recon3d.pcd import xyz


def intercepts(a):
    """Rate of the head (deg/s), and each ring's azimuth relative to the head, from az = head(round) + c_ring: every return is
    compared only with returns of its own firing round, so the head's rate and its variations drop out."""
    p = xyz(a); ring = a["ring"].astype(int); az = np.arctan2(p[:, 1], p[:, 0]); t = a["timestamp"].astype(float); t0 = t.min()
    rd = np.round((t - t0 - (DT[ring] - DT[0]) * 1e-6) / 166.667e-6).astype(int); rd -= rd.min(); n = rd.max() + 1; c = np.zeros(64); z = np.exp(1j * az)

    def mean(key, v, size):                                                      # circular mean per key, then the median around it
        m = np.bincount(key, v.real, size) + 1j * np.bincount(key, v.imag, size); m = np.angle(m); d = np.angle(v * np.exp(-1j * m[key])); o = np.lexsort((d, key))
        k, s, cnt = np.unique(key[o], return_index=True, return_counts=True); out = np.full(size, np.nan); out[k] = m[k] + d[o][s + cnt // 2]; return out
    for _ in range(30):
        head = mean(rd, z * np.exp(-1j * c[ring]), n); new = mean(ring, z * np.exp(-1j * head[rd]), 64); new = np.where(np.isfinite(new), new, 0)
        if np.abs(np.angle(np.exp(1j * (new - c)))).max() < 1e-7:
            break
        c = new
    c[np.bincount(ring, minlength=64) < 50] = np.nan; ok = np.isfinite(head); h = np.unwrap(head[ok])
    return np.degrees(np.polyfit(np.nonzero(ok)[0] * 166.667e-6, h, 1)[0]), np.degrees(c)


def main(table, out):
    H = np.genfromtxt(table, delimiter=",", skip_header=1, encoding="utf-8-sig"); assert len(H) == 64 and np.allclose(H[:, 1], ELEV, atol=2e-3), "not this sensor's table"
    S = SP.Sweeps("kb04"); C, w = [], []
    for i in range(200, 6800, 220):
        r, q = intercepts(S[i]); w.append(r); C.append((q - np.nanmedian(q) + 180) % 360 - 180)
    c = np.nanmedian(C, 0); w = float(np.median(w)); d = (DT - DT[0]) * 1e-6; best = None
    for s in (1, -1):
        y = c - w * d - s * H[:, 2]; A = np.c_[np.ones(64), -w * d]; x, *_ = np.linalg.lstsq(A, y, rcond=None); r = y - A @ x; sd = float(r.std(ddof=2))
        if best is None or sd < best["residual_sd_deg"]:
            best = dict(sense=s, q=float(x[1]), q_se=float(sd * np.sqrt(np.linalg.inv(A.T @ A)[1, 1])), residual_sd_deg=sd, by_channel_deg=np.round(y - x[0], 4).tolist())
    best.update(rate_deg_s=w, sweeps=len(C), turn_in_round_deg=float(w * d[-1]), verdict="ignored" if 0.7 <= best["q"] <= 1.3 else "accounted for" if abs(best["q"]) < 0.3 else "undecided")
    Path(out).write_text(json.dumps(best, indent=1)); print({k: v for k, v in best.items() if k != "by_channel_deg"}); print(best["by_channel_deg"][::7])


if __name__ == "__main__":
    main(*sys.argv[1:3])
