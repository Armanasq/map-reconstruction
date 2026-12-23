"""Chapter 38: the visibility rules on minutes that did not serve to write them.

    python -W error -m labs.ch38.minutes OUT.json [--smoke | --next]

The rule that asks both rings (recon3d/change.py, ask) was written on two sweeps of Keble College 04, 200 s after its
start, and first counted on the minute that contains them. Here the same count is made on other minutes, for four rules:
one beam, both rings, four beams (ask_four), and the count filter (fewer than 3 sweeps in the 10 cm voxel). A fifth, the
control, asks as many beams as ask_four but takes the next column on the wrong side of the point, so that the point does
not lie among the beams. If false answers come from the azimuth of the beams, four beams must remove more of them than
the control.

A minute: 50 sweeps, one every 1.2 s, reference poses, returns to 30 m, a synthetic walker who crosses 5 m ahead of the
sensor's place after 30 s. A return is judged by the sweeps at least 10 s away and called gone by the lab's rule (through
>= 2 and >= confirmed). Stayed: within 5 cm of the survey in the square of 40 m around the middle of the minute; the
survey is used for this count only. Shares in 5 m blocks give the errors.

Written before the first run (23 December):
 M1 (accounting) the minute 04:200 gives the numbers printed on the hands-on page: 1,122,795 returns, 1,335 on the
    walker, 780,776 stayed, one beam 97.4 % and 6.68 %, both rings 92.0 % and 0.27 %, count filter 97.5 % and 19.89 %
 M2 (known answer) on 60 planes with points anywhere between the beams four beams never answer "through"
    (tests/test_change.py), and the answers in a box cast by Open3D are right
 M3 ask_four is worth having if, over all minutes but 04:200, it accuses at most 0.8 times as many returns that stayed as
    both rings do, all minutes together, and the median of its loss on the walker is at most 5 percentage points
 Predictions: both rings accuse fewer than one beam in every minute (known already for 04:80, 04:500 and 03:60 from an
    independent check, blind for the others); four beams remove more than the control in every minute
The first list named 04:650, 03:340 and oq01:300, which run past the end of their recordings. They became 04:600, 03:220
and oq01:200, and 03:200 became 03:140, before any of these had been judged.
Added after three minutes had been judged, because one beam found only 19 % of the walker in one of them: how many of
the walker's returns get an answer at all. The three were run again for this, with the same counts otherwise.
Smoke: the minute 04:200 alone. Full: ten minutes of three recordings, two of them of another site. Each takes about
five minutes. --next does one that is missing and stops, and the last one writes OUT.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from recon3d import change as H, spires as SP
from recon3d.observations import survey_square

MINUTES = [("kb04", 80), ("kb04", 200), ("kb04", 350), ("kb04", 500), ("kb04", 600), ("kb03", 60), ("kb03", 140),
           ("kb03", 220), ("oq01", 100), ("oq01", 200)]
MADE_ON = ("kb04", 200)
PAGE = dict(returns=1122795, walker=1335, stayed=780776, one=(97.4, 6.68), both=(92.0, 0.27), few=(97.5, 19.89))
RULES = ("one", "both", "four", "control", "few")


def load_minute(key, second):
    ts, T = SP.tum(SP.seq_dir(key) / "processed/trajectory/gt-tum.txt"); sweeps = SP.Sweeps(key)
    start = np.searchsorted(sweeps.t, sweeps.t[0] + second); out = []
    for i in start + np.arange(0, 600, 12):
        raw = sweeps[int(i)]; x = SP.deskew(raw, ts, T, rmax=30.0); keep = ~SP.dual_duplicate_mask(raw)[x["keep"]]
        G = SP.interp(ts, T, [np.median(x["t"][keep])])[0] @ SP.T_BASE_LIDAR
        out.append(dict(p=x["p"][keep], origin=x["o"][keep], ring=x["ring"][keep], o=G[:3, 3], R=G[:3, :3],
                        t=sweeps.t[i] - sweeps.t[start]))
    middle = out[25]; side, ahead = (middle["R"][:2, a] / np.linalg.norm(middle["R"][:2, a]) for a in (1, 0))
    for s in out:
        s["walker"] = np.zeros(len(s["p"]), bool)
        if 20 <= s["t"] <= 40:
            s["p"], s["walker"] = H.add_walker(s["p"], s["origin"], middle["o"][:2] + 5 * ahead + 1.2 * (s["t"] - 30) * side)
    return out, middle["o"][:2] - 20


def wrong_side(image, q, out):
    """ask_four with the next column on the side where the point is not."""
    out = out.copy(); t = np.flatnonzero(out == H.THROUGH); az, el, r = H.to_sensor(q[t], image["o"], image["R"])
    k, _, other = H.beams_around(image, az, el); c, limit = H.cell_of(az), r + H.margin(r)
    farther, stopped = np.ones(len(t), bool), np.zeros(len(t), bool)
    for ring in (k, other):
        turn = (az - image["az"][ring, c] + np.pi) % (2 * np.pi) - np.pi
        seen = image["near"][ring, (c - np.where(turn >= 0, 1, -1)) % H.CELLS]
        with np.errstate(invalid="ignore"):
            farther &= seen > limit; stopped |= seen <= limit
    out[t[~farther]] = H.NONE; out[t[stopped]] = H.CONFIRMED
    return out


def judge(key, second):
    minute, low = load_minute(key, second); points = np.concatenate([s["p"] for s in minute])
    walker = np.concatenate([s["walker"] for s in minute]); n = [len(s["p"]) for s in minute]
    times = np.array([s["t"] for s in minute]); source = np.repeat(np.arange(len(minute)), n)
    tally = {r: np.zeros((2, len(points)), np.int16) for r in RULES[:-1]}
    for j, s in enumerate(minute):
        image = H.range_image(s["p"], s["ring"], s["o"], s["R"]); far = np.abs(times - times[j]) >= 10
        far[j] = False; i = np.flatnonzero(far[source]); q = points[i]; both = H.ask(image, q)
        for rule, a in (("one", H.ask(image, q, both=False)), ("both", both), ("four", H.ask_four(image, q)),
                        ("control", wrong_side(image, q, both))):
            tally[rule][0, i] += a == H.THROUGH; tally[rule][1, i] += a == H.CONFIRMED
    gone = {r: H.gone(*x) for r, x in tally.items()}
    voxel = np.unique(np.floor(points / 0.1).astype(int), axis=0, return_inverse=True)[1].ravel()
    visits = np.unique(np.column_stack([voxel, source]), axis=0)[:, 0]
    gone["few"] = np.bincount(visits, minlength=voxel.max() + 1)[voxel] < 3
    inside = ((points[:, :2] > low) & (points[:, :2] < low + 40)).all(1); stayed = np.zeros(len(points), bool)
    stayed[inside] = cKDTree(survey_square(key, low, 40.0)).query(points[inside], distance_upper_bound=0.05)[0] < 0.05
    stayed &= ~walker; block = {r: H.by_block(points[stayed, :2], gone[r][stayed]) for r in RULES}
    out = dict(recording=key, second=second, returns=len(points), walker=int(walker.sum()), stayed=int(stayed.sum()),
               rules={r: dict(found=int(gone[r][walker].sum()), accused=int(gone[r][stayed].sum())) for r in RULES})
    for r, x in tally.items():                       # how many of the walker's returns got an answer, and how many got two "through"
        out["rules"][r].update(walker_answered=int((x.sum(0) > 0)[walker].sum()), walker_two_through=int((x[0] >= 2)[walker].sum()),
                               stayed_answered=int((x.sum(0) > 0)[stayed].sum()))
    d, se, blocks = H.difference(block["four"], block["both"])
    out["four_minus_both"] = dict(points=100 * d, se=100 * se, blocks=blocks)
    return out


def pct(m, r):
    return 100 * m["rules"][r]["found"] / m["walker"], 100 * m["rules"][r]["accused"] / m["stayed"]


def main(path, smoke, stop=False):
    t0, res, part = time.time(), dict(minutes=[], made_on=list(MADE_ON)), Path(str(path) + ".part")
    done = json.loads(part.read_text()) if part.exists() and not smoke else {}     # a stopped run goes on where it was
    done = {k: m for k, m in done.items() if "walker_answered" in m["rules"]["one"]}
    for key, second in [MADE_ON] if smoke else MINUTES:
        name = f"{key}:{second}"; new = name not in done; m = done.get(name) or judge(key, second); res["minutes"].append(m); done[name] = m
        if not smoke:
            part.write_text(json.dumps(done))
        print(f"{key} {second:3d} s: {m['returns']:,} returns, {m['walker']:,} walker, {m['stayed']:,} stayed; found/accused "
              + ", ".join(f"{r} {pct(m, r)[0]:.1f}/{pct(m, r)[1]:.2f}" for r in RULES), f"({time.time() - t0:.0f} s)", flush=True)
        if stop and new and len(done) < len(MINUTES):
            return
    first = next(m for m in res["minutes"] if (m["recording"], m["second"]) == MADE_ON)
    res["M1"] = bool(all(first[k] == PAGE[k] for k in ("returns", "walker", "stayed")) and all(
        abs(pct(first, r)[0] - PAGE[r][0]) <= 0.051 and abs(pct(first, r)[1] - PAGE[r][1]) <= 0.0051 for r in ("one", "both", "few")))
    others = [m for m in res["minutes"] if m is not first]
    if others:
        total = lambda r: sum(m["rules"][r]["accused"] for m in others)
        loss = [pct(m, "both")[0] - pct(m, "four")[0] for m in others]
        res["M3"] = dict(accused={r: total(r) for r in RULES}, stayed=sum(m["stayed"] for m in others), ratio=total("four") / total("both"),
                        ratio_control=total("control") / total("both"), walker_loss_median=float(np.median(loss)), walker_loss=loss)
        res["M3"]["PASS"] = bool(res["M3"]["ratio"] <= 0.8 and res["M3"]["walker_loss_median"] <= 5)
        res["predictions"] = dict(both_below_one=all(pct(m, "both")[1] < pct(m, "one")[1] for m in others),
                                  four_below_control=all(pct(m, "four")[1] < pct(m, "control")[1] for m in others))
    Path(path).write_text(json.dumps(res, indent=1))
    print("M1", res["M1"], "M3", res.get("M3"), res.get("predictions"))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv, "--next" in sys.argv)
