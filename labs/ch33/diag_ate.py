"""Cause test for the full run's trajectory error: ATE 0.60 m after one similarity alignment over the walk, where the
prediction was below 0.5 m and the smoke run (60 s) gave 0.080 m.

    python -W error -m labs.ch33.diag_ate RUN_DIR OUT_JSON          (RUN_DIR holds track.json of the full run)

Rule, written before this script ran. H1 (accumulated drift, not local error): aligning each 60 s window of the
trajectory on its own (similarity, Umeyama 1991) gives a median window ATE below 0.15 m and below a third of the
global ATE. The scale of each window against the global alignment is reported; a spread of several percent would
say the drift includes scale.
Result (runs/ch33/diag_ate.json): H1 refuted. The eleven 60 s windows, each aligned on its own, have ATEs of 0.10 to
0.55 m, median 0.25 m, against 0.60 m globally; window scales 0.977 to 1.003. The error is local as much as
accumulated. Next test: labs/ch33/diag_spacing.py.
"""
import json, sys
from pathlib import Path
import numpy as np
from recon3d import spires as SP
from labs.ch33.sfm import umeyama


def main(run, out):
    tr = json.loads((Path(run) / "track.json").read_text()); t = np.array(tr["t"]); P = np.array(tr["P_aligned"])
    ts, T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"); G = SP.interp(ts, T, t)[:, :3, 3]
    ok = np.isfinite(G[:, 0]); t, P, G = t[ok], P[ok], G[ok]
    e = G - P; glob = float(np.sqrt((e ** 2).sum(1).mean())); rows = []
    for a in np.arange(t[0], t[-1] - 30, 60.0):
        m = (t >= a) & (t < a + 60)
        if m.sum() >= 10:
            s, R, tt = umeyama(P[m], G[m], True); r = G[m] - (s * P[m] @ R.T + tt)
            rows.append(dict(t0=float(a - t[0]), poses=int(m.sum()), ate_m=float(np.sqrt((r ** 2).sum(1).mean())), scale=s,
                             err_global_m=float(np.sqrt((e[m] ** 2).sum(1).mean()))))
    w = np.array([r["ate_m"] for r in rows]); sc = np.array([r["scale"] for r in rows])
    res = dict(global_ate_m=glob, windows=rows, median_window_ate_m=float(np.median(w)), scale_min=float(sc.min()), scale_max=float(sc.max()))
    res["H1_supported"] = bool(res["median_window_ate_m"] < 0.15 and res["median_window_ate_m"] < glob / 3)
    print({k: v for k, v in res.items() if k != "windows"}); Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
