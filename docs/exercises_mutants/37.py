"""Mistakes that the tests of Chapter 37's programming exercises have to catch (docs/tools/check_exercises.py)."""

CELLS = '''import numpy as np

def visible(P, f, size, vox=0.05):
    h, w = size
    d = np.linalg.norm(P, axis=1)
    x, y = (f * P[:, :2] / P[:, 2:] + [(w - 1) / 2, (h - 1) / 2]).T
    ok = np.flatnonzero((x >= 0) & (x < w) & (y >= 0) & (y < h))
    cell = (y[ok] // 4).astype(int) * w + (x[ok] // 4).astype(int)
    near = np.full(cell.max() + 1, np.inf)
    np.minimum.at(near, cell, d[ok])
    seen = np.zeros(len(P), bool)
    seen[ok] = d[ok] <= near[cell] + np.maximum(0.1, 0.02 * d[ok])
    return seen
'''

MUTANTS = {
    "ch37-closing": {
        "the cells of 4 x 4 pixels": CELLS,
        "the outline not taken back": [("            hidden[i] &= near[at[i] + dy * W + dx] < limit[i]", "            pass")],
        "the point's own radius in the second step": [("np.unique(radius[at])", "np.unique(R)"), ("(radius[at] == r)", "(R == r)")],
        "discs of half a voxel": [("np.sqrt(3) * vox", "0.5 * vox")],
        "discs of one voxel, too small for a map's random samples": [("np.sqrt(3) * vox", "0.7 * vox")],
        "the same radius at every range": [("* d / z**2) + 1", "* 0 + 10) + 1")],
        "no tolerance for the thickness of the surface": [("d - np.maximum(0.10, 0.02 * d)", "d")],
        "a tolerance of half a metre and 40 %": [("np.maximum(0.10, 0.02 * d)", "np.maximum(0.5, 0.4 * d)")],
        "points outside the image forgotten": [("(x >= -pad) & (x < w + pad) & (y >= -pad) & (y < h + pad)", "inside")],
        "points outside the image called visible": [("seen[front] = inside & ~hidden", "seen[front] = ~hidden")],
        "one covered pixel is enough to be seen": [("hidden = inside & (near[at] < limit)", "hidden = inside & (near[at] < 0)")],
        "the larger range wins": [("np.minimum.at(near, j, di)", "near[j] = np.where(np.isinf(near[j]), di, np.maximum(near[j], di))")],
    },
    "ch37-halves": {
        "fitted on everything": [("C[~judged, c], truth[~judged, c]", "C[:, c], truth[:, c]")],
        "fitted where it is judged": [("C[~judged, c], truth[~judged, c]", "C[judged, c], truth[judged, c]")],
        "the colours of the squares exchanged": [("% 2 == 1", "% 2 == 0")],
        "A's line for both": [("line = np.polyfit(C[", "line = np.polyfit(A[")],
        "one line for all channels": [("C[~judged, c], truth[~judged, c]", "C[~judged].ravel(), truth[~judged].ravel()")],
        "a gain without an offset": [("np.polyfit(C[~judged, c], truth[~judged, c], 1)", "[C[~judged, c] @ truth[~judged, c] / (C[~judged, c] @ C[~judged, c]), 0]")],
        "the truth fitted to the colour": [("np.polyfit(C[~judged, c], truth[~judged, c], 1)", "np.polyfit(truth[~judged, c], C[~judged, c], 1)")],
        "truncated and not rounded down": [("np.floor(xy / block).astype(int)", "(xy / block).astype(int)")],
        "A minus B": [("off[1] - off[0]", "off[0] - off[1]")],
        "points drawn and not squares": [("np.unique(ij[judged], axis=0, return_inverse=True)", "None, np.arange(judged.sum())")],
        "the two colourings drawn separately": [("means.std(ddof=1)", "np.hypot(*(np.std(np.bincount(square.ravel(), o)[pick].sum(1) / count[pick].sum(1)) for o in off))")],
        "the error divided by the number of draws": [("means.std(ddof=1)", "means.std(ddof=1) / draws**0.5")],
        "squared errors": [("np.abs(e).mean(1)", "(e**2).mean(1)")],
    },
    "ch37-planes": {
        "the range interpolated": [("out[hit] = (n * a).sum(1) / (n * cam.unproject(q[hit])).sum(1)",
            "t = tri.transform[s[hit]]; w = np.einsum('nij,nj->ni', t[:, :2], q[hit] - t[:, 2]); w = np.column_stack([w, 1 - w.sum(1)]); out[hit] = (w * r[tri.simplices[s[hit]]]).sum(1)")],
        "the inverse range interpolated": [("out[hit] = (n * a).sum(1) / (n * cam.unproject(q[hit])).sum(1)",
            "t = tri.transform[s[hit]]; w = np.einsum('nij,nj->ni', t[:, :2], q[hit] - t[:, 2]); w = np.column_stack([w, 1 - w.sum(1)]); out[hit] = 1 / (w / r[tri.simplices[s[hit]]]).sum(1)")],
        "the points of the interpolation, not the cut of the ray": [("out[hit] = (n * a).sum(1) / (n * cam.unproject(q[hit])).sum(1)",
            "t = tri.transform[s[hit]]; w = np.einsum('nij,nj->ni', t[:, :2], q[hit] - t[:, 2]); w = np.column_stack([w, 1 - w.sum(1)]); out[hit] = np.linalg.norm(np.einsum('ni,nij->nj', w, corners), axis=1)")],
        "the last triangle for pixels outside": [("hit = s >= 0", "hit = s >= -1")],
        "the depth along the axis": [("(n * cam.unproject(q[hit])).sum(1)", "(n * cam.unproject(q[hit])).sum(1) * cam.unproject(q[hit])[:, 2]")],
        "the corner's ray for the pixel's": [("(n * cam.unproject(q[hit])).sum(1)", "(n * a).sum(1) * np.linalg.norm(a, axis=1)")],
    },
}
