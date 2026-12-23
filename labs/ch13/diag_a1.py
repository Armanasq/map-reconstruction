"""Why A1 of replicates.py failed: at 20 m blocks its closed form gives 0.950 of floor.json's bootstrap error, where within
5 % was demanded.

    python -W error -m labs.ch13.diag_a1 RUNS_CH13/replicates results/ch13/diag_a1

Two explanations, with what each demands, written before the run (maps 0 and 10, precision at 5 cm, blocks of 5, 10, 20 m):
  data    the cells hold other hits, points or blocks than floor.py used. Then floor.py's own bootstrap (2,000 draws, seed 13)
          on these cells would not give floor.json's error. Refuted if it does, to 1e-3 of it, at all three sides.
  method  the closed form replaces the resampled number of points by its mean, and 2,000 draws scatter by 1.6 %. Then the closed
          form must lie within 3 % of a bootstrap with 400,000 draws, and floor.json within 4 x 1.6 % of it, at all three sides.
"""
import json, sys
from pathlib import Path
import numpy as np
from labs.ch13.replicates import ROOT, TILE


def main(run, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); files = sorted((Path(run) / "work/cells_walk_20").glob("[0-9]*.npz"))
    C = np.concatenate([np.load(f)["counts"][[0, 10], 0][:, [0, 2]] for f in files], 2)                     # map, (points, hits at 5 cm), cell
    i, j = np.divmod(np.arange(TILE * TILE), TILE); t = np.array([int(f.stem) for f in files])
    x = ((t // 10_000 - 1000)[:, None] * TILE + i).ravel(); y = ((t % 10_000 - 1000)[:, None] * TILE + j).ravel()
    lab = json.loads((ROOT / "results/ch13/floor/full/floor.json").read_text())["by_block"]; res = {}

    def drawn(N, H, n, seed):
        rng = np.random.default_rng(seed); m = N.shape[1]; d = []
        for _ in range(n // 2000):
            W = rng.multinomial(m, np.full(m, 1 / m), size=2000); d.append((W @ H[0]) / (W @ N[0]) - (W @ H[1]) / (W @ N[1]))
        return float(np.concatenate(d).std())
    for s in (5, 10, 20):
        used = C[:, 0].sum(0) > 0; _, b = np.unique((x[used] // s) * 100_000 + y[used] // s, return_inverse=True)
        N, H = (np.stack([np.bincount(b, C[k, q][used]) for k in (0, 1)]) for q in (0, 1))
        e = (H - H.sum(1, keepdims=True) / N.sum(1, keepdims=True) * N) / N.sum(1, keepdims=True); closed = float(np.sqrt(((e[0] - e[1]) ** 2).sum()))
        said = lab[str(s)]["se_precision_diff"]; same, many = drawn(N, H, 2000, 13), drawn(N, H, 400_000, 1)
        res[str(s)] = dict(blocks=N.shape[1], blocks_in_floor=lab[str(s)]["blocks"], floor=said, same_draws_on_these_cells=same, many_draws=many, closed_form=closed,
                           floor_over_many=said / many, closed_over_many=closed / many)
    res["data_refuted"] = all(abs(v["same_draws_on_these_cells"] / v["floor"] - 1) < 1e-3 for v in res.values())
    res["method_supported"] = all(abs(v["closed_over_many"] - 1) < 0.03 and abs(v["floor_over_many"] - 1) < 0.064 for k, v in res.items() if k != "data_refuted")
    (out / "diag_a1.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
