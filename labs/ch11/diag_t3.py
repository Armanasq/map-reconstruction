"""Check T3 of Chapter 11, applied as it was written: consecutive file times are 0.1 s apart within 1 ms, apart from
counted gaps.

    python -W error -m labs.ch11.diag_t3 OUT_DIR

The published survey recorded T3 as passed without testing it (see labs/ch11/survey.py, History). This reads the time in
every file name of Keble College 04's raw sweeps, not the sweeps, and applies survey.spacing to them. It also says how far a
time computed from the sweep's number alone, first time + 0.1 s x number, drifts from the time in the name.
Known answers, written before the run: spacing() passes on exact 0.1 s steps with one sweep taken out and counts one
missing; it fails on a step of 97 ms, and on the published record's counts it must find 710 intervals, 96 to 102 ms,
and no missing sweep.
"""
import json, sys
from pathlib import Path
import numpy as np
from labs.ch11.survey import spacing
from recon3d.spires import Sweeps


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    t = 0.1 * np.arange(50); g = spacing(np.delete(t, 20)); v = t.copy(); v[21:] -= 0.003; b = spacing(v)
    known = dict(gap=g, short_step=b, PASS=bool(g["PASS"] and g["missing_sweeps"] == 1 and not b["PASS"] and b["missing_sweeps"] == 0))
    s = Sweeps("kb04").t; s = s - s[0]; d = np.diff(s); off = np.abs(d - 0.1) > 1e-3
    drift = s - 0.1 * np.arange(len(s))
    res = dict(known_answers=known, sweeps=len(s), T3=spacing(s), shorter=int((d[off] < 0.1).sum()), longer=int((d[off] > 0.1).sum()),
               share_off=float(off.mean()), interval_ms=dict(min=1e3 * float(d.min()), median=1e3 * float(np.median(d)), mean=1e3 * float(d.mean()), max=1e3 * float(d.max())),
               drift_of_numbered_time_s=dict(max_abs=float(np.abs(drift).max()), end=float(drift[-1])))
    (out / "diag_t3.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
