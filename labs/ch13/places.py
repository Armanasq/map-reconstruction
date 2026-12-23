"""Do conclusions of Chapters 16 and 18 that rest on 10 m blocks survive blocks of 40 m?

    python -W error -m labs.ch13.places RUNS results/ch13/places        # RUNS: folder with ch16/units/full and ch18/weights/full

Read are the hits and points per block of 10 m that labs.ch16.units kept, and the samples with block and count of
labs.ch18.weights. Blocks of 20 and 40 m join four and sixteen of 10 m. Where the grid of the larger blocks starts is arbitrary,
so the error is given for every start (Chapter 16: 4 and 16; Chapter 18: 4 each). Paired bootstrap, 2,000 draws.

Check, written before the first run: P1, known answer: with 10 m blocks every difference is the published one within 1e-9 (Chapter
18: 1e-6), and its error the published one within 6 % (two sets of 2,000 draws agree within 4 x 1.6 %).
"""
import json, sys
from pathlib import Path
import numpy as np
import labs.ch18.weights as W

ROOT = Path(__file__).resolve().parents[2]


def join(k, f, a, b):
    """Block numbers i * 100000 + j of f x f blocks of the old grid, which starts a and b old blocks earlier."""
    k = np.asarray(k).astype(np.int64); i = (k + 50_000) // 100_000; return ((i + a) // f) * 100_000 + (k - i * 100_000 + b) // f


def error(A, B, f, a, b, nb=2000):
    """Difference of two hit ratios given as (blocks, hits, points), its paired bootstrap error, and the number of blocks."""
    ka, kb = join(A[0], f, a, b), join(B[0], f, a, b); u = np.unique(np.r_[ka, kb])
    w = np.random.default_rng(13).multinomial(len(u), np.full(len(u), 1 / len(u)), nb); s = lambda k, v: w @ np.bincount(np.searchsorted(u, k), v, len(u))
    return float(A[1].sum() / A[2].sum() - B[1].sum() / B[2].sum()), float((s(ka, A[1]) / s(ka, A[2]) - s(kb, B[1]) / s(kb, B[2])).std()), len(u)


def main(runs, out):
    runs, out = Path(runs), Path(out); out.mkdir(parents=True, exist_ok=True); res = {}
    z = {m: dict(np.load(runs / f"ch16/units/full/{m}.npz")) for m in ("points", "poisson_trim")}
    said = json.loads((ROOT / "results/ch16/units/full/units.json").read_text())["precision"]
    for unit in ("votes", "area"):
        res[f"16 trimmed Poisson - points, precision, {unit}"] = dict(published=[said[unit]["poisson_trim"][k] for k in ("diff", "se")], tol=1e-9, sides={
            str(10 * f): [error(z["poisson_trim"][unit], z["points"][unit], f, a, b) for a in range(f) for b in range(f)] for f in (1, 2, 4)})
    W.MAPS = ("points", "equal", "cos2"); Z = []
    for i in range(4):
        q = np.load(runs / f"ch18/weights/full/square_{i}.npz"); info = json.loads(str(q["info"]))
        Z.append({k: q[k] for k in q.files if k == "q_block" or k.rsplit("_", 1)[0] in W.MAPS} | dict(q_w=info["survey_near_path"] / len(q["q_block"])))
    said = json.loads((ROOT / "results/ch18/weights/full/report.json").read_text())["at_m1"]["cos2-equal"]; sides = {"precision": {}, "recall": {}}
    for f in (1, 2, 4):
        for a, b in [(0, 0)] if f == 1 else [(a, b) for a in (0, f // 2) for b in (0, f // 2)]:
            c, n = W.curves([{k: join(v, f, a, b) if k == "q_block" or k.endswith("_b") else v for k, v in q.items()} for q in Z], 2000)
            for j, name in enumerate(sides):
                d = c["cos2"][j][0] - c["equal"][j][0]; sides[name].setdefault(str(10 * f), []).append((float(d[0]), float(np.nanstd(d[1:])), n))
    for name in sides:
        res[f"18 cos2 - equal, {name}"] = dict(published=[said[name], said[name + "_se"]], tol=1e-6, sides=sides[name])
    for v in res.values():
        d, e, _ = v["sides"]["10"][0]; v["P1"] = abs(d - v["published"][0]) < v.pop("tol") and abs(e / v["published"][1] - 1) < 0.06
        v["errors"] = {s: [min(x[1] for x in r), max(x[1] for x in r)] for s, r in v["sides"].items()}; v["blocks"] = {s: [min(x[2] for x in r), max(x[2] for x in r)] for s, r in v["sides"].items()}
        v["difference_in_40m_errors"] = [abs(d) / v["errors"]["40"][1], abs(d) / v["errors"]["40"][0]]; del v["sides"]
    rec = dict(comparisons=res, P1=dict(PASS=all(v["P1"] for v in res.values()))); (out / "places.json").write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))
    return rec["P1"]["PASS"]


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:3]) else 1)
