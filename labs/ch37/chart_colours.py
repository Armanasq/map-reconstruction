"""Draw one place of the map coloured under three tests of visibility, beside the survey's colours (Section 37.5).

    python -W error -m labs.ch37.chart_colours DIR [STEM]

DIR is the output of diag_colour.py for the smoke or the full run (map.npy, views.npz, survey.npz). Writes STEM{,-dark,-narrow,-narrow-dark}.webp,
by default docs/assets/ch37/colours, and prints the numbers of the place and the lines for the page. The survey is used for evaluation only.

The place is found by a rule and not chosen by eye. A window of 8 x 5 m is moved over the map in steps of 4 m, on a grid turned by 20 degrees, the
direction of most walls. At each stop it looks from above and from four sides, each side at the 8 m behind it, from 0.5 m below the ground
(5th percentile of the heights) to 4.5 m above it. In pixels of 10 cm the point nearest to the viewer counts. A window is a candidate if
at least 70 % of its pixels hold a point, 80 % of these have a survey point within 10 cm, and 60 % of them have a colour under both rules compared.
The one drawn has the largest share of pixels whose colour changes by more than 10 levels (mean of the three channels, before
gain and offset) between no test and the corrected rule.

Colours are the median of the first six views. One gain and one offset per channel, fitted between the colours of the 4 x 4 cells and the survey on
the whole map, are applied to all three rules, so the panels differ by their views alone.

Checks, written before the first run. The smoke run is this program on the folder of the 60 s:
 D1 the map has as many points, and each rule colours as many of them, as diag_cell's record says. No difference allowed. diag_cell counted them
    while it went through the images, this program counts them in the stored views.
 D2 with this program's gain and offset the median difference from the survey is diag_cell's `survey_as_published` for no test and for the
    cells to 0.01 levels, on the same number of points. diag_cell looked up the survey by a program of its own.
 D3 drawing, by hand: seen from the south, a point 1 m to the east lies to the right, one 1 m up lies above, and of two points in one line the
    southern one is drawn. Seen from above, the point to the east lies to the right and the northern one above. The same holds after the turn of the grid.
 D4 the picture is looked at in both themes and both widths: no empty or mirrored panel, points without a colour can be told from coloured ones.

After the first smoke run the points were drawn as discs of 10 cm instead of 7 cm, to close gaps between them, and points without a
colour in magenta instead of stripes. The rule for the place, the checks and the fit are as they were before it. The text alternative describes the place of the full run.
"""
import json, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from labs.ch37.diag_colour import median_colour

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs/tools"))
import figures                                                         # noqa: E402

RULES = {"none": "no test", "cell": "4 × 4 cells", "closed": "corrected rule"}
TURN, WIDE, HIGH, STEP, LEVELS = np.radians(20.0), 8.0, 5.0, 4.0, 10
c, s = np.cos(TURN), np.sin(TURN); GRID = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])                # map to grid coordinates
# rows: right on the page, up on the page, away from the viewer; in grid coordinates
VIEWS = {"above": [[1, 0, 0], [0, 1, 0], [0, 0, -1]], "south": [[1, 0, 0], [0, 0, 1], [0, 1, 0]], "north": [[-1, 0, 0], [0, 0, 1], [0, -1, 0]],
         "west": [[0, -1, 0], [0, 0, 1], [1, 0, 0]], "east": [[0, 1, 0], [0, 0, 1], [-1, 0, 0]]}


def nearest_points(p, size, disc=0.0):
    """Index of the point nearest to the viewer in each pixel, -1 where there is none; row 0 is at the bottom. p: right, up, depth in the window."""
    nx, ny = round(WIDE / size), round(HIGH / size); r = int(np.ceil(disc / size)); best = np.full(nx * ny, -1)
    d = np.stack(np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1)), -1).reshape(-1, 2)
    who, cell = [], []
    for o in d[np.hypot(*d.T) * size <= disc]:
        k = np.floor(p[:, :2] / size).astype(int) + o; ok = np.all((k >= 0) & (k < [nx, ny]), 1); who.append(np.nonzero(ok)[0]); cell.append(k[ok] @ [1, nx])
    who, cell = np.concatenate(who), np.concatenate(cell); far = np.argsort(-p[who, 2], kind="stable"); best[cell[far]] = who[far]      # the nearest is written last
    return best.reshape(ny, nx)


def windows(G):
    """Every window with its points: view, corner in page coordinates, indices, points relative to the corner."""
    b = np.floor(G[:, :2] / STEP).astype(int); lo = b.min(0); b -= lo; n = b.max(0) + 2; key = b @ [1, n[0]]; order = np.argsort(key, kind="stable"); cut = np.searchsorted(key[order], np.arange(n[0] * n[1] + 1))
    for i in range(n[0] - 1):
        for j in range(n[1] - 1):
            at = np.concatenate([order[cut[q]:cut[q + 1]] for q in (i + n[0] * j, i + 1 + n[0] * j, i + n[0] * (j + 1), i + 1 + n[0] * (j + 1))])
            if len(at) < 4000:                                          # 5 cm points: 8 x 5 m filled to 70 % holds far more
                continue
            x0, y0 = (np.array([i, j]) + lo) * STEP; low = np.percentile(G[at, 2], 5) - 0.5; Q = G[at]
            for name, V in VIEWS.items():
                p = Q @ np.array(V, float).T; corner = np.array([p_.min() for p_ in (np.array([[x0, y0, 0], [x0 + 8, y0 + 8, 0]]) @ np.array(V, float).T).T])
                corner[1] = corner[1] if name == "above" else low; q = p - corner; ok = np.all((q[:, :2] >= 0) & (q[:, :2] < [WIDE, HIGH]), 1)
                yield name, corner, at[ok], q[ok]


def find(G, colour, seen):
    """The window whose picture changes most, and how many windows were candidates."""
    has = {r: np.isfinite(colour[r][:, 0]) for r in RULES}; both = has["none"] & has["closed"]; change = np.zeros(len(G), np.float32)
    change[both] = np.abs(colour["none"][both] - colour["closed"][both]).mean(1); found = []
    for name, corner, at, q in windows(G):
        k = nearest_points(q, 0.10); k = at[k[k >= 0]]
        if len(k) >= 0.7 * WIDE * HIGH * 100 and seen[k].mean() >= 0.8 and both[k].mean() >= 0.6:
            found.append((float((change[k] > LEVELS).sum() / both[k].sum()), name, corner, at, q))
    shares = np.array([f[0] for f in found]); return found[int(shares.argmax())], shares


def by_hand():
    """D3."""
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 3, 0], [0, 3, 1.0]]); good = []
    for turned in (False, True):
        for name, right, up, front in (("south", 1, 2, 0), ("above", 1, 3, 4)):
            q = (P @ GRID @ GRID.T if turned else P) @ np.array(VIEWS[name], float).T + [2.05, 1.05, 0]; k = nearest_points(q, 0.1)
            at = lambda i: tuple(np.argwhere(k == i)[0]) if (k == i).any() else None
            o = at(0) or at(2)                                          # from above the point 1 m up covers the origin
            good.append(at(right) is not None and at(right)[1] == o[1] + 10 and at(right)[0] == o[0] and at(front) is not None)
            good.append((at(up) or at(front))[0] == o[0] + (10 if name == "south" else 30) and (at(up) or at(front))[1] == o[1])
            good.append(at(3) is None)                                  # behind the origin from the south, under the higher point from above
    a = GRID @ [np.cos(TURN), np.sin(TURN), 0]; return bool(all(good) and np.allclose(a, [1, 0, 0]))


def main(folder, stem):
    kind = folder.name; ref = json.loads((ROOT / f"results/ch37/diag_cell/{kind}.json").read_text()); M = np.load(folder / "map.npy"); colour, views = {}, {}
    with np.load(folder / "views.npz") as f:
        for r in RULES:
            A = {k: f[k] for k in (f"C_{r}_first", f"k_{r}_first")}; at = np.nonzero((A[f"k_{r}_first"] != 65535).any(1))[0]
            colour[r] = np.full((len(M), 3), np.nan, np.float32); colour[r][at] = median_colour(A, r, "first", at); views[r] = A[f"k_{r}_first"]; del A
    with np.load(folder / "survey.npz") as f:
        d, survey = f["d"], f["rgb"]
    count = {r: int(np.isfinite(v[:, 0]).sum()) for r, v in colour.items()}; off = [len(M) - ref["map_points"]] + [count[r] - ref["settings"][r]["coloured"] for r in RULES]
    print("D1", "PASS" if not any(off) else "FAIL", "points and coloured points minus the record:", off)

    near = d <= 0.03; pair = near & np.isfinite(colour["none"][:, 0]) & np.isfinite(colour["cell"][:, 0]); truth = survey[pair].astype(np.float64)
    line = [np.polyfit(colour["cell"][pair, ch].astype(np.float64), truth[:, ch], 1) for ch in range(3)]
    fitted = {r: np.stack([np.polyval(line[ch], v[:, ch]) for ch in range(3)], 1).astype(np.float32) for r, v in colour.items()}
    miss = lambda r, k: np.abs(fitted[r][k].astype(np.float64) - survey[k]).mean(1); rec = ref["survey_as_published"]
    diff = {r: float(np.median(miss(r, pair))) for r in ("none", "cell")}; print("D2", "PASS" if pair.sum() == rec["points"] and all(abs(diff[r] - rec[r]["median"]) <= 0.01 for r in diff) else "FAIL",
                                                                              "points", int(pair.sum()), "of", rec["points"], "medians", diff, "record", {r: rec[r]["median"] for r in diff})
    print("D3", "PASS" if by_hand() else "FAIL"); print("gain and offset, red green blue:", [[round(float(v), 3) for v in q] for q in line])

    G = M @ GRID.T; (share, view, corner, at, q), shares = find(G, colour, d <= 0.10)
    print(f"{len(shares)} candidate windows, share of changed pixels: median {np.median(shares):.3f}, 90th percentile {np.percentile(shares, 90):.3f}, drawn {share:.3f}")
    k = nearest_points(q, 0.02, 0.05); shown = at[np.unique(k[k >= 0])]; centre = (np.array([WIDE / 2, HIGH / 2, 4]) + corner) @ np.array(VIEWS[view], float) @ GRID
    print(f"seen from {view}, centre of the window at x {centre[0]:.1f}, y {centre[1]:.1f}, points at z {np.median(M[shown, 2]):.1f} m; {len(at):,} points in it, {len(shown):,} in the picture")
    print("without a colour, in the picture:", {r: int(np.isnan(colour[r][shown, 0]).sum()) for r in RULES}, "no survey point within 10 cm:", int((d[shown] > 0.10).sum()))
    both = np.isfinite(colour["none"][shown, 0]) & np.isfinite(colour["closed"][shown, 0]); print(f"changed by more than {LEVELS} levels, no test to corrected rule: {(np.abs(colour['none'][shown] - colour['closed'][shown])[both].mean(1) > LEVELS).mean():.3f} of {both.sum():,}")
    lost = [(v[:, :, None] != w[:, None]).all(2)[v != 65535].mean() for v, w in [(views["none"][shown], views["closed"][shown])]][0]      # both lists are the first six in time
    print(f"of the views that colour these points without a test, the corrected rule rejects {lost:.3f}")
    k3 = shown[near[shown] & np.all([np.isfinite(colour[r][shown, 0]) for r in RULES], 0)]; print(f"median difference from the survey on {len(k3):,} points of the picture:", {r: round(float(np.median(miss(r, k3))), 1) for r in RULES})
    own = {}
    for r in RULES:                                                     # the score of the chapter fits each colouring by itself
        ok = near & np.isfinite(colour[r][:, 0]); g = [np.polyfit(colour[r][ok, ch].astype(np.float64), survey[ok, ch], 1) for ch in range(3)]
        own[r] = round(float(np.median(np.mean([np.abs(np.polyval(g[ch], colour[r][k3, ch].astype(np.float64)) - survey[k3, ch]) for ch in range(3)], 0))), 1)
    print("the same with a gain and offset for each rule:", own)

    fig, ax = plt.subplots(2, 2, figsize=(8.6, 6.2), sharex=True, sharey=True); ny, nx = k.shape
    for a, (name, title) in zip(ax.flat, [*RULES.items(), ("survey", "survey's own colours")]):
        values = survey.astype(np.float32) if name == "survey" else fitted[name]; ok = d <= 0.10 if name == "survey" else np.isfinite(values[:, 0])
        im = np.zeros((ny, nx, 4), np.uint8); i = at[k]; f = k >= 0; im[f, 3] = 255; none = f & ~ok[i]; col = f & ok[i]; im[col, :3] = np.clip(values[i[col]], 0, 255).round(); im[none, :3] = (225, 60, 180)
        a.imshow(im, origin="lower", extent=(0, WIDE, 0, HIGH), interpolation="nearest"); a.set_title(title, fontsize=10); a.set_xticks(range(0, 9, 2)); a.set_yticks(range(0, 6))
        a.set_facecolor("none")
    for a in ax[1]:
        a.set_xlabel("distance (m)")
    for a in ax[:, 0]:
        a.set_ylabel("distance (m)" if view == "above" else "height (m)")
    print(figures.save(fig, stem, "../assets/ch37/colours", ALT))


ALT = ("The same 8 by 5 m of ground from above in four panels. In the survey's colours a grey path runs along the left edge and the rest is green lawn. The 4 by 4 cells and the corrected rule "
       "show the same path and a duller green lawn, the corrected rule with a sharper edge. Without a test there is no path: the left half is mottled brown and blue-grey, and the right half is dark green.")

if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs/assets/ch37/colours")
