"""What one firing of the LiDAR reports: the recording as a grid of firings, and a model of a firing. Written in Chapter 22.

A firing reports nothing, one echo, or two, the first and the last. A scene is what lies along the beam, a dict with one entry per
surface element in r (range in metres), e (probability that it is there), b (backscatter), t (share of light it lets through, one
way) and c (cosine of incidence); w (elements, rays), the share of each sub-ray an element covers; and a (rays,), the light each
sub-ray carries, adding up to 1. Optional: pf, bf, tf, an unmapped object in front (probability, backscatter, transmittance), and
pc, the probability of an echo without a cause.
"""
import itertools

import numpy as np
from scipy.stats import norm

from .pcd import xyz

PULSE, S0, SPREAD = 0.5, 1e-4, 0.5               # pulse (standard deviation in metres of range, Section 6.4); detection threshold and its spread
NEAREST, FARTHEST, PLACES = 0.1, 60.0, 16        # where an unmapped object or a stray echo can be: PLACES equally likely ranges


# the recording (Section 22.1)

def firings(a):
    """A sweep as firings: four arrays (64, 600), one row per ring and one column per 0.6 degrees. The range of the nearest and the
    farthest return, and the intensity of each; NaN where nothing came back."""
    p = xyz(a); r = np.linalg.norm(p, axis=1); turn = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360 / 0.6
    near, far, near_i, far_i = np.full((4, 64, 600), np.nan)
    for k in range(64):
        m = np.flatnonzero(a["ring"] == k)
        if not len(m):
            continue
        offset = np.angle(np.exp(2j * np.pi * turn[m]).mean()) / (2 * np.pi)
        m = m[np.argsort(r[m], kind="stable")]; col = np.round(turn[m] - offset).astype(int) % 600
        far[k, col] = r[m]; far_i[k, col] = a["intensity"][m]                            # of returns in one place the last one stays
        near[k, col[::-1]] = r[m[::-1]]; near_i[k, col[::-1]] = a["intensity"][m[::-1]]
    return near, far, near_i, far_i


def flanked(near, far, near_i):
    """For every firing whose two neighbours on each side agree among themselves within 5 cm and have one echo: the ranges and
    intensities before and after it. Arrays (64, 600), NaN elsewhere."""
    at = lambda x, k: np.roll(x, -k, axis=1)
    single = np.abs(far - near) < 0.02; before, after = at(near, -1), at(near, 1)
    ok = at(single, -2) & at(single, -1) & at(single, 1) & at(single, 2)
    ok &= (np.abs(at(near, -2) - before) < 0.05) & (np.abs(at(near, 2) - after) < 0.05)
    return [np.where(ok, x, np.nan) for x in (before, after, (at(near_i, -2) + at(near_i, -1)) / 2, (at(near_i, 1) + at(near_i, 2)) / 2)]


# the light that comes back, and what the receiver makes of it (Sections 22.3 to 22.5)

def signals(scene, there):
    """The elements that are there (n,), nearest first: their indices and the signal each sends back."""
    light = np.array(scene["a"], float); index, out = [], []
    for j in np.argsort(scene["r"], kind="stable"):
        if not there[j]:
            continue
        index.append(j); out.append(scene["b"][j] * scene["c"][j] / scene["r"][j] ** 2 * np.sum(light * scene["w"][j]))
        light *= np.where(np.asarray(scene["w"][j]) > 0, scene["t"][j] ** 2, 1.0)        # there and back
    return np.array(index, int), np.array(out)


def detected(signal, threshold=S0, spread=SPREAD):
    """Probability that a return of this signal is noticed."""
    return norm.cdf((np.log(np.maximum(signal, 1e-300)) - np.log(threshold)) / spread)


def echoes(r, h, pulse=PULSE):
    """Positions of the tops of a sum of bells at r (n,) with heights h (n,), nearest first."""
    r, h = np.asarray(r, float), np.asarray(h, float)
    if len(r) < 2:
        return r.copy()
    order = np.argsort(r); r, h = r[order], h[order]; out = []
    for part in np.split(np.arange(len(r)), np.flatnonzero(np.diff(r) > 8 * pulse) + 1):  # farther apart they do not touch
        q, g = r[part], h[part]
        slope = lambda x: np.sum(g * (q - x[:, None]) * np.exp(-0.5 * ((x[:, None] - q) / pulse) ** 2), axis=1)
        x = np.arange(q[0] - pulse / 10, q[-1] + pulse / 10, pulse / 50); s = slope(x)    # every top lies between the outer two
        lo = x[:-1][(s[:-1] > 0) & (s[1:] <= 0)]; hi = lo + pulse / 50
        for _ in range(45):                                                               # halve the bracket around each sign change
            mid = (lo + hi) / 2; up = slope(mid) > 0; lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        out.extend((lo + hi) / 2)
    return np.array(out)


# every way a firing can go (Sections 22.6 and 22.7)

def outcomes(scene, pulse=PULSE, threshold=S0, spread=SPREAD):
    """All hidden cases of a firing as (probability, which elements are there, which returns were noticed, echo positions). With an
    unmapped object the indices of the elements shift by one: it is element 0."""
    m = len(scene["r"]); spots = lambda far: NEAREST + (np.arange(PLACES) + 0.5) / PLACES * (far - NEAREST)
    pf, pc = scene.get("pf", 0.0), scene.get("pc", 0.0); full = lambda x, v: np.r_[v, x]
    objects = [(1 - pf, None)] + ([(pf / PLACES, x) for x in spots(np.min(scene["r"]))] if pf > 0 else [])
    strays = [(1 - pc, None)] + ([(pc / PLACES, x) for x in spots(FARTHEST)] if pc > 0 else [])
    for q0, place in objects:
        s = scene
        if place is not None:
            s = dict(r=full(scene["r"], place), b=full(scene["b"], scene["bf"]), t=full(scene["t"], scene["tf"]), c=full(scene["c"], 1.0),
                     w=np.vstack([np.ones(len(scene["a"])), scene["w"]]), a=scene["a"])
        for there in itertools.product((True, False), repeat=m):
            q1 = q0 * np.prod(np.where(there, scene["e"], 1 - np.asarray(scene["e"])))
            if q1 == 0:
                continue
            index, S = signals(s, there if place is None else (True, *there)); p = detected(S, threshold, spread)
            for seen in itertools.product((True, False), repeat=len(S)):
                q2 = q1 * np.prod(np.where(seen, p, 1 - p)) if len(S) else q1
                if q2 == 0:
                    continue
                k = np.flatnonzero(seen); r, h = np.asarray(s["r"], float)[index[k]], S[k]
                for q3, x in strays:                                                      # a stray echo has the middle height of the others
                    if x is None:
                        yield q2 * q3, there, index[k], echoes(r, h, pulse)
                    else:
                        yield q2 * q3, there, index[k], echoes(np.r_[r, x], np.r_[h, np.median(S) if len(S) else threshold], pulse)


def events(scene, **receiver):
    """Probabilities (3,) that the firing reports nothing, one echo, two echoes."""
    P = np.zeros(3)
    for q, _, _, x in outcomes(scene, **receiver):
        P[min(len(x), 2)] += q
    return P


def sample(scene, n, rng, pulse=PULSE, threshold=S0, spread=SPREAD):
    """The same firing n times, each played through once with random numbers; counts (3,) of nothing, one, two. No unmapped sources.
    Shares only `signals` and `detected` with the enumeration: the tops are counted on a grid."""
    m = len(scene["r"]); there = rng.random((n, m)) < scene["e"]; luck = rng.random((n, m)); count = np.zeros(3, int)
    x = np.arange(np.min(scene["r"]) - 4 * pulse, np.max(scene["r"]) + 4 * pulse, pulse / 50)
    for case in np.unique(there, axis=0):
        index, S = signals(scene, case); mine = luck[np.all(there == case, axis=1)][:, index]
        if not len(S):
            count[0] += len(mine); continue
        for seen, times in zip(*np.unique(mine < detected(S, threshold, spread), axis=0, return_counts=True)):
            r, h = np.asarray(scene["r"], float)[index[seen]], S[seen]
            f = np.sum(h[:, None] * np.exp(-0.5 * ((x - r[:, None]) / pulse) ** 2), axis=0)
            count[min(np.sum((f[1:-1] > f[:-2]) & (f[1:-1] >= f[2:]) & (f[1:-1] > 1e-200)), 2)] += times   # below 1e-308 f is a staircase
    return count
