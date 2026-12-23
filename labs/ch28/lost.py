"""When the watch of the programming exercise raises an alarm on real sweeps (Chapter 28, "Knowing that you are lost").

    python -m labs.ch28.lost OUT.json jump     # about 2 minutes
    python -m labs.ch28.lost OUT.json quiet    # about 9 minutes, added to the same file
    python -m labs.ch28.lost OUT.json smoke    # the first 60 sweeps

Two-pass odometry without a gyroscope on Keble College 04, started twice: at sweep 0 for 90 s, a stretch where it stays on
course, and at sweep 2550 for 20 s, the run of Step 4 on the hands-on page, where it jumps.
Known answer, checked first: a made-up run with a jump at sweep 400 gives 398 to 402 and the same run without it gives None.
"""
import json, re, sys
from pathlib import Path
import numpy as np
from recon3d import spires as SP
from recon3d.odometry import Odometry, read_sweep


def solution(name):
    """The code of the exercise that defines `name`, as the page prints it, so that the record belongs to it."""
    page = next(Path(__file__).resolve().parents[2].glob("docs/28-*/exercises.qmd")).read_text()
    code = next(c for c in re.findall(r"```\{\.python \.solution\}\n(.*?)```", page, re.S) if f"def {name}(" in c)
    space = {}; exec(code, space); return space


def known(watch):
    g = np.random.default_rng(0); rms = 0.05 * (1 + 0.08 * g.normal(size=1500)); share = 0.54 + 0.015 * g.normal(size=1500)
    jump = np.clip((np.arange(1500) - 399) / 5, 0, 1)
    quiet, lost = watch(rms, share), watch(rms + 0.28 * jump, share - 0.20 * jump)
    return dict(PASS=quiet is None and lost is not None and 398 <= lost <= 402, quiet=quiet, jump_at_400=lost)


def run(space, first, count):
    """Drive the odometry and give its numbers to the watch; every registration is also judged alone (row = 1)."""
    sweeps, o = SP.Sweeps("kb04"), Odometry(passes=2)
    for k in range(first, first + count):
        o.step(*read_sweep(sweeps[k]))
    rms, share = (np.array([getattr(f, a) for f in o.fits]) for a in ("rms", "overlap"))
    good, bad = list(range(min(50, len(rms)))), []
    for k in range(50, len(rms)):  # the rule of the solution without its stop
        past = good[-50:]; worse = max(space["beyond"](rms[past], rms[k]), space["beyond"](-share[past], -share[k]))
        bad.append(bool(worse > 5))
        if not bad[-1]: good.append(k)
    longest = max((len(r) for r in "".join("x" if b else " " for b in bad).split()), default=0)
    alarm = space["first_lost"](rms, share)
    return dict(first_sweep=first, registrations=len(rms), alarm=alarm, alarm_seconds=None if alarm is None else round((alarm + 1) * 0.1, 1),
                suspicious=sum(bad), longest_row=longest, rms_m=rms.round(4).tolist(), share=share.round(4).tolist())


if __name__ == "__main__":
    space = solution("first_lost"); K1 = known(space["first_lost"]); print("known answer:", K1)
    if not K1["PASS"]: sys.exit("the known answer failed")
    name, path = sys.argv[2], Path(sys.argv[1])
    out = json.loads(path.read_text()) if path.exists() else {}
    out["K1"], out[name] = K1, run(space, *dict(jump=(2550, 200), quiet=(0, 900), smoke=(0, 60))[name])
    print(name, {k: v for k, v in out[name].items() if k not in ("rms_m", "share")})
    path.write_text(json.dumps(out) + "\n")
