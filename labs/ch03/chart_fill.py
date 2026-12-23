"""Section 3.4: ten poses out and back along a corridor, and the fill-in of their Cholesky factor in two orders.

    python -m labs.ch03.chart_fill
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee
from labs.ch03.graph import H_of
from labs.plate import BLUE, GREY, INK, ORANGE, plate, plt

N = 10; LOOPS = [(0, 9), (1, 8), (2, 7), (3, 6)]; EDGES = [(k, k + 1) for k in range(N - 1)] + LOOPS
XY = np.array([(k, 0) if k < 5 else (9 - k, 1) for k in range(N)], float)
H = H_of(N, EDGES)


def eliminate(order):
    """The entries below the diagonal of L, by the rule of the text: a pose that leaves joins all its later neighbours."""
    link = [{j for j in range(N) if H[order[i], order[j]] and i != j} for i in range(N)]; out = set()
    for i in range(N):
        later = {j for j in link[i] if j > i}; out |= {(j, i) for j in later}
        for j in later:
            link[j] |= later - {j}
    return out


fig, axs = plt.subplots(1, 3, figsize=(8.6, 3.3))
ax = axs[0]
for i, j in EDGES:
    ax.plot(*XY[[i, j]].T, color=GREY if j == i + 1 else BLUE, lw=2, ls="-" if j == i + 1 else "--", zorder=1)
ax.plot(*XY.T, "o", ms=15, color=INK, zorder=2)
for k, (x, y) in enumerate(XY):
    ax.text(x, y, str(k), color="w", ha="center", va="center", zorder=3)
ax.text(1.5, -.42, "way out", color=GREY, ha="center", va="top"); ax.text(1.5, 1.42, "way back", color=GREY, ha="center")
ax.set(xlim=(-.5, 4.5), ylim=(-1.2, 2.2), title="Ten poses,\nfour loop closures"); ax.set_aspect("equal"); ax.axis("off")
rcm = [int(k) for k in reverse_cuthill_mckee(csr_matrix(H), symmetric_mode=True)]
for ax, name, order in ((axs[1], "Time order", list(range(N))), (axs[2], "Reverse Cuthill–McKee", rcm)):
    P = H[np.ix_(order, order)]; low = eliminate(order); L = np.linalg.cholesky(P)
    assert low == {(int(a), int(b)) for a, b in zip(*np.nonzero(L)) if a > b}         # the numerical factor has the same entries
    old = [(i, j) for i, j in low if P[i, j]]; new = [(i, j) for i, j in low if not P[i, j]]
    assert len(old) == len(EDGES)
    ax.plot(range(N), range(N), "s", color=GREY, ms=7); ax.plot([j for _, j in old], [i for i, _ in old], "s", color=BLUE, ms=7, label="edge")
    ax.plot([j for _, j in new], [i for i, _ in new], "X", color=ORANGE, ms=7, label="fill-in")
    ax.set(xlim=(-.6, N - .4), ylim=(N - .4, -.6), xticks=range(N), yticks=range(N), xticklabels=order, yticklabels=order, title=f"{name}\n{len(new)} entries filled in", xlabel="pose")
    ax.set_aspect("equal"); ax.grid(False); ax.legend(loc="upper right", handletextpad=.2)
    print(name, order, len(new))
axs[1].set_ylabel("pose")
plate(fig, "03-mathematical-toolkit", "fill",
      "Left, ten numbered poses, five on the way out and five on the way back, joined along the path and by four loop closures across. Middle, the lower triangle of the factor in time order, with crosses filling the space between the diagonal and the loop closures. Right, the factor in reverse Cuthill-McKee order, a band two entries wide with few crosses.")
