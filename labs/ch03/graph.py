"""Chapter 3: the sparsity of a pose graph built from the Keble College 04 trajectory, and what ordering does to it.

    SPIRES_ROOT=<dataset root> python -m labs.ch03.graph OUT_DIR

Nodes: the reference poses at 1 Hz. Edges: consecutive nodes (odometry), and a loop closure from node j to the node i
nearest to it in position, if they are within 2 m and at least 60 s apart (at most one per j). The information matrix
H of a pose graph has a 6 x 6 block wherever two nodes share an edge; its pattern is the node adjacency plus the
diagonal, which is what is factored here (scalar entries: graph Laplacian + identity, symmetric positive definite).

Checks, written before running (bookkeeping known answers):
 G1 nnz(H) = n + 2 x (number of edges).
 G2 with the loop closures removed, the Cholesky factor in time order has exactly 2n - 1 nonzeros (a chain is
    tridiagonal and does not fill in).
 G3 a second factorisation (SuperLU, column order fixed, no pivoting) gives the same nonzero count of L in each order.
History: the first run counted |L| > 1e-12 and G3 failed (time order 7,879 against SuperLU's 32,591). A test found the
cause: fill-in is structural, and the fill entries far from the band are tiny but not zero. An exact L != 0 count and a
symbolic elimination game both give SuperLU's numbers. The count is now exact; the 1e-12 count is kept as nnz_L_above_1em12.
Measured: nonzeros of the factor in time order, in a random order and in reverse Cuthill-McKee order. Writes
graph.json and graph.png (three spy plots).
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.spatial import cKDTree
from recon3d import spires as S
from recon3d.runrec import RunRecord


def H_of(n, edges):
    i, j = np.array(edges).T if len(edges) else (np.array([], int), np.array([], int))
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr(); A = ((A + A.T) > 0).astype(float)
    return (np.diag(np.asarray(A.sum(1)).ravel() + 1.0) - A.toarray())


def nnz_chol(H, order):
    L = np.linalg.cholesky(H[np.ix_(order, order)]); return int((L != 0).sum()), L


def main(out):
    path = S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt"; out = Path(out)
    with RunRecord(out, dict(rate_hz=1, loop_radius_m=2.0, loop_min_gap_s=60.0), [path]) as rec:
        ts, T = S.tum(path); keep = np.r_[0, np.nonzero(np.diff(np.floor(ts - ts[0])))[0] + 1]
        t, p = ts[keep], T[keep][:, :3, 3]; n = len(t)
        odo = [(k, k + 1) for k in range(n - 1)]
        tree = cKDTree(p); loops = []
        for j in range(n):
            cand = [i for i in tree.query_ball_point(p[j], 2.0) if t[j] - t[i] >= 60.0]
            if cand: loops.append((min(cand, key=lambda i: np.linalg.norm(p[i] - p[j])), j))
        H = H_of(n, odo + loops); nnzH = int((H != 0).sum())
        G1 = dict(nnz=nnzH, expected=n + 2 * len(odo + loops), PASS=nnzH == n + 2 * len(odo + loops))
        Hc = H_of(n, odo); G2 = dict(nnz_L=nnz_chol(Hc, np.arange(n))[0], expected=2 * n - 1); G2["PASS"] = G2["nnz_L"] == G2["expected"]
        orders = dict(time=np.arange(n), random=np.random.default_rng(0).permutation(n),
                      rcm=reverse_cuthill_mckee(coo_matrix(H).tocsr(), symmetric_mode=True))
        fac = {k: nnz_chol(H, o) for k, o in orders.items()}
        slu = {k: int(splu(csc_matrix(H[np.ix_(o, o)]), permc_spec="NATURAL", diag_pivot_thresh=0.0,
                           options=dict(SymmetricMode=True)).L.nnz) for k, o in orders.items()}
        G3 = dict(superlu=slu, PASS=all(slu[k] == fac[k][0] for k in fac))
        res = dict(nodes=n, odometry_edges=len(odo), loop_edges=len(loops), nnz_H=nnzH, dense_entries=n * n,
                   nnz_L={k: v[0] for k, v in fac.items()},
                   nnz_L_above_1em12={k: int((np.abs(v[1]) > 1e-12).sum()) for k, v in fac.items()}, nnz_L_lower_dense=n * (n + 1) // 2, G1=G1, G2=G2, G3=G3,
                   loop_pairs_first=[list(map(int, x)) for x in loops[:5]])
        res["PASS"] = bool(G1["PASS"] and G2["PASS"] and G3["PASS"]); rec.extra["PASS"] = res["PASS"]
        (out / "graph.json").write_text(json.dumps(res, indent=1))
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(9, 9.6), dpi=150); ax = ax.ravel()
        panels = [("H, time order", H != 0), ("L, time order", fac["time"][1] != 0), ("L, random order", fac["random"][1] != 0),
                  ("L, reverse Cuthill-McKee", fac["rcm"][1] != 0)]
        for a, (title, M) in zip(ax, panels):
            yy, xx = np.nonzero(M); a.scatter(xx, yy, s=0.6, c="#257de0", linewidths=0, rasterized=True)
            a.set_xlim(0, n); a.set_ylim(n, 0); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values(): sp.set_color("#7a766e")
            a.set_title(f"{title}\n{int(M.sum()):,} nonzeros", color="#7a766e", fontsize=15)
        fig.savefig(out / "graph.png", transparent=True, bbox_inches="tight"); plt.close(fig)
    print(json.dumps({k: v for k, v in res.items() if k != "loop_pairs_first"}))


if __name__ == "__main__":
    main(sys.argv[1])
