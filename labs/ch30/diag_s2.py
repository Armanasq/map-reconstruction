"""Cause test for S1-S3 of sessions.py (smoke: S2 median 5.04 cm and 2.18 deg over 9 loops, S1 0.28 m and 2.47 deg,
GNC kept 1 of 9 loops, S3 9 < 10).

    python -W error -m labs.ch30.diag_s2 OUT_DIR [--smoke]

Hypothesis H_traj: the submaps are blurred by the VILENS trajectory, whose poses come at 2.7 Hz (03) and 1.1 Hz (04) on average and are
interpolated for every sweep and its de-skewing twist (the same mechanism as H_blur in loops.py). Test: the whole
session lab run with the reference trajectory of each session in place of VILENS (diagnostic only; the lab never does
this). Rule, written before running: H_traj is supported if S2's median is at most 5 cm and 0.5 deg; refuted otherwise.
"""
import json, sys
from pathlib import Path

from labs.ch30 import sessions as SS

if __name__ == "__main__":
    out = Path(sys.argv[1]); smoke = "--smoke" in sys.argv
    SS.main(out, smoke, source="gt")
    r = json.loads((out / ("smoke" if smoke else "full") / "gt" / "sessions.json").read_text())
    s2 = r["S2"]; v = "supported" if (s2["n"] and s2["median_m"] <= 0.05 and s2["median_deg"] <= 0.5) else "refuted"
    print("H_traj", v, s2); (out / "diag_s2.json").write_text(json.dumps(dict(S2=s2, S3=r["S3"], S1=r["S1"], H_traj=v), indent=1))
