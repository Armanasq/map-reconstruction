"""Chapter 25: two fused maps of a square from one pass over its returns, and their scores per block of ground and per least count of updates."""
import os, zlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d.tsdf import fade
import labs.ch15.accumulate as A
import labs.ch16.surfaces as M
import labs.ch18.fusion as F
import labs.ch18.weights as W
import labs.ch20.obs as O
from labs.ch13.floor import blocks

LEAST = np.array([1, 2, 3, 5, 8, 10, 12, 15, 20, 30, 50])
BLOCK_M, SMOKE_M, SMOKE_BLOCK_M, DRAWS = 10.0, 10.0, 2.0, 2000
CORES = int(os.environ.get("SCORE_CORES", "-1"))
RESULTS = Path(__file__).resolve().parents[2] / "results"
G = O.G                                                                 # the survey of the region, shared with Chapter 20's functions


def fields(O_, P, lo_k, hi_k, chunk=500_000):
    """weights.fields for two of its maps: (keys, {weights: (D, W)}, number of updates)."""
    parts = []
    for c in range(0, len(P), chunk):
        k, d, _ = F.updates(O_[c:c + chunk], P[c:c + chunk], "proj"); m = np.all((k[:, :2] >= lo_k) & (k[:, :2] < hi_k), 1); k, d = k[m], d[m]
        f = fade(d, F.TRUNC, W.SHELF); parts.append(W.merge([(A.pack(k), np.stack([np.ones(len(d)), d, f, f * d], 1))]))
        if len(parts) > 6:
            parts = [W.merge(parts)]
    k, s = W.merge(parts); return k, dict(equal=(s[:, 1] / s[:, 0], s[:, 0]), fade=(s[:, 3] / s[:, 2], s[:, 2])), s[:, 0]


def seed(tag, sq):
    return np.random.default_rng(zlib.crc32(repr((tag, sq)).encode()))              # as obs.job


def tally(key, lev, hit, u):
    """Per block u and least count: how many (hit) entries reach it."""
    L = len(LEAST); t = np.bincount(np.searchsorted(u, key) * (L + 1) + lev, hit, len(u) * (L + 1)).reshape(len(u), L + 1)
    return np.cumsum(t[:, ::-1], 1)[:, ::-1][:, 1:]


def reached(q, X, lev):
    """For each point q the highest level among the map points X within M.TAU of it, 0 if there is none."""
    out = np.zeros(len(q), np.int8); todo = np.arange(len(q))
    for m in range(len(LEAST), 0, -1):
        s = lev >= m
        if s.any() and len(todo):
            hit = cKDTree(X[s]).query(q[todo], distance_upper_bound=M.TAU, workers=4)[0] < M.TAU; out[todo[hit]] = m; todo = todo[~hit]
    return out


def score(v, f, count, sq, rng):
    """Counts per block and least count of one mesh, and its samples."""
    X, n = W.samples(v, f, count, rng); lev = np.searchsorted(LEAST, n, "right").astype(np.int8); g = G["near"][sq]; r = reached(G["survey"][g], X, lev)
    hit = G["tree"].query(X, distance_upper_bound=M.TAU, workers=CORES)[0] < M.TAU
    bx, bg = blocks(X, G["side"], G["org"]), G["near_blk"][sq]; u = np.unique(np.r_[bx, bg])
    return dict(block=u, p_n=tally(bx, lev, np.ones(len(X)), u), p_hit=tally(bx, lev, hit, u), r_hit=tally(bg, r, np.ones(len(g)), u),
                r_n=np.bincount(np.searchsorted(u, bg), None, len(u)).astype(float)), (X, lev, hit)


def add(tables):
    """The tables of several squares as one."""
    u = np.unique(np.concatenate([t["block"] for t in tables])); out = dict(block=u)
    for k in ("p_n", "p_hit", "r_hit", "r_n"):
        s = np.zeros((len(u),) + tables[0][k].shape[1:])
        for t in tables:
            s[np.searchsorted(u, t["block"])] += t[k]
        out[k] = s
    return out


def f1(p, r):
    p, r = np.asarray(p, float), np.asarray(r, float); s = p + r
    return 100 * 2 * p * r / np.where(s > 0, s, 1.0)


def rates(t):
    """Precision, recall and F1 per least count over all blocks."""
    p = t["p_hit"].sum(0) / np.maximum(t["p_n"].sum(0), 1); r = t["r_hit"].sum(0) / t["r_n"].sum(); return p, r, f1(p, r)


def gain(ta, ja, tb, jb, draws=DRAWS, seed_=13):
    """F1 of map a at its least count minus F1 of map b at its own, and its error by the paired bootstrap over blocks."""
    u = np.unique(np.r_[ta["block"], tb["block"]])
    w = np.r_[np.ones((1, len(u))), np.random.default_rng(seed_).multinomial(len(u), np.full(len(u), 1 / len(u)), draws)]
    def one(t, j):
        c = w[:, np.searchsorted(u, t["block"])]; n = c @ t["r_n"]
        return f1(c @ t["p_hit"][:, j] / np.maximum(c @ t["p_n"][:, j], 1), c @ t["r_hit"][:, j] / np.maximum(n, 1))
    d = one(ta, ja) - one(tb, jb); return float(d[0]), float(d[1:].std())


def four_squares(cnt, n):
    """The n-th 2 x 2 block of squares, taken greedily by returns, not overlapping. The first is obs.region's."""
    rank = sorted(((sum(cnt.get((i + a, j + b), 0) for a in (0, 1) for b in (0, 1)), (i, j)) for i, j in cnt), reverse=True); used, out = set(), []
    for _, (i, j) in rank:
        sq = [(i + a, j + b) for a in (0, 1) for b in (0, 1)]
        if not used & set(sq):
            out.append(sq); used |= set(sq)
        if len(out) == n:
            return out[-1]
    raise ValueError(f"fewer than {n} blocks")
