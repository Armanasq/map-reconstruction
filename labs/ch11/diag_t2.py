"""Diagnostic for the Chapter 11 smoke failure of T2 (a sweep's points span more than 0.1002 s).

    python -m labs.ch11.diag_t2 OUT_DIR

Hypothesis: a sweep holds slightly more than one revolution, so its latest firings repeat azimuths of its earliest.
For the 50 smoke sweeps: the span, the azimuth swept (unwrapped, from the earliest to the latest return of ring 0),
and how many slots of the last 1 ms share ring and azimuth (0.05 deg) with a slot of the first 1 ms. Also the same
for the next sweep: do its first returns repeat the azimuths of this sweep's last? Writes diag_t2.json.
"""
import json, sys
from pathlib import Path
import numpy as np
from recon3d.pcd import xyz
from recon3d.spires import Sweeps


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); S = Sweeps("kb04"); rows = []
    for i in np.linspace(0, len(S) - 2, 50).astype(int):
        a = S[int(i)]; p = xyz(a); t = a["timestamp"] - S.t[i]; ring = a["ring"].astype(int); az = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360
        o = np.argsort(t); r0 = o[ring[o] == 0]; sw = np.degrees(np.unwrap(np.radians(az[r0])))
        late, early = t > t.max() - 1e-3, t < 1e-3
        key = lambda m: set(zip(ring[m], np.round(az[m] / 0.05).astype(int)))
        b = S[int(i) + 1]; pb = xyz(b); tb = b["timestamp"] - S.t[i + 1]; azb = np.degrees(np.arctan2(pb[:, 1], pb[:, 0])) % 360
        nb = set(zip(b["ring"].astype(int)[tb < 1e-3], np.round(azb[tb < 1e-3] / 0.05).astype(int)))
        rows.append(dict(sweep=int(i), span_s=float(t.max()), ring0_swept_deg=float(abs(sw[-1] - sw[0])), next_gap_s=float(S.t[i + 1] - S.t[i]),
                         late_slots=len(key(late)), late_also_early=len(key(late) & key(early)), late_also_next_start=len(key(late) & nb),
                         az_first=float(az[o[0]]), az_last=float(az[o[-1]])))
    res = dict(rows=rows, span_max_s=max(r["span_s"] for r in rows), over_0_1002=sum(r["span_s"] > 0.1002 for r in rows))
    (out / "diag_t2.json").write_text(json.dumps(res, indent=1))
    for r in rows:
        if r["span_s"] > 0.1002 or r is rows[0]:
            print({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()})
    print(res["span_max_s"], res["over_0_1002"])


if __name__ == "__main__":
    main(sys.argv[1])
