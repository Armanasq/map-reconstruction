"""Has a point of a map gone, or was it only hidden, missed or misplaced? One sweep is
asked through its range image, many sweeps are asked in turn. Written in Chapter 38.
Metres, radians.

A range image is a dict: near, el and az (rings, cells) hold the range, elevation and
azimuth of the nearest return of each cell, NaN where nothing came back; o and R are the
pose of the sweep, world from sensor. Answers: 0 no answer, 1 through, 2 confirmed,
3 hidden."""

import numpy as np

RINGS, CELLS = 64, 600  # 0.6 degrees of azimuth, the firing step of the sensor
NONE, THROUGH, CONFIRMED, HIDDEN = 0, 1, 2, 3


# --------------------------------------------------------- one sweep as an image (38.1)
def to_sensor(q, o, R):
    """Azimuth, elevation and range of world points q (n, 3) from a sensor at o, R."""
    v = (q - o) @ R
    r = np.linalg.norm(v, axis=1)
    return np.arctan2(v[:, 1], v[:, 0]), np.arcsin(v[:, 2] / np.maximum(r, 1e-9)), r


def cell_of(az):
    return np.floor((az + np.pi) / (2 * np.pi / CELLS)).astype(np.int64) % CELLS


def range_image(p, ring, o, R):
    """The nearest return of every ring and azimuth cell of one sweep."""
    az, el, r = to_sensor(p, o, R)
    cell = ring.astype(np.int64) * CELLS + cell_of(az)
    order = np.argsort(-r)  # farthest first, so that the nearest is written last
    image = dict(o=o, R=R)
    for name, value in (("near", r), ("el", el), ("az", az)):
        pixels = np.full(RINGS * CELLS, np.nan)
        pixels[cell[order]] = value[order]
        image[name] = pixels.reshape(RINGS, CELLS)
    return image


def beams_around(image, az, el):
    """For directions (n,): the ring whose return in that azimuth cell is nearest in
    elevation (-1: empty column), the angle left to it, and the nearest ring whose
    return lies on the other side of the direction (-1: none)."""
    n = np.arange(len(el))
    off = image["el"][:, cell_of(az)] - el  # (rings, n), NaN where nothing came back
    size = np.where(np.isfinite(off), np.abs(off), np.inf)
    k = np.argmin(size, axis=0)
    left = size[k, n]
    size[np.sign(off) == np.sign(off[k, n])] = np.inf
    other = np.argmin(size, axis=0)
    found = np.isfinite(size[other, n]) & np.isfinite(left)
    return np.where(np.isfinite(left), k, -1), left, np.where(found, other, -1)


# ------------------------------------------------------------ the question to one sweep
def margin(r, floor=0.15, share=0.02):
    """The difference in range that still counts as the same surface."""
    return np.maximum(floor, share * r)


def ask(image, q, both=True, voxel=0.10, slack=np.radians(0.1), reach=30.0):
    """The answer of one sweep about points q (n, 3). The beam that passed closest
    decides; with both, it may say "through" only if the next ring on the other side of
    the point ended beyond it as well. On a plane that excludes a false "through" for
    points at the azimuth of the beams, and not beside them: see ask_four."""
    az, el, r = to_sensor(q, image["o"], image["R"])
    k, left, other = beams_around(image, az, el)
    asked = (k >= 0) & (left <= np.arctan(voxel / 2 / np.maximum(r, 1e-9)) + slack)
    asked &= (r > 0.5) & (r <= reach)
    c, tau = cell_of(az), margin(r)
    seen = np.where(asked, image["near"][k, c], np.nan)
    out = np.full(len(q), NONE)
    with np.errstate(invalid="ignore"):
        out[np.abs(seen - r) <= tau] = CONFIRMED
        out[seen < r - tau] = HIDDEN
        passed = seen > r + tau
        if both:
            beside = np.where(other >= 0, image["near"][other, c], np.nan)
            out[passed & (beside <= r + tau)] = CONFIRMED  # a surface in the gap
            passed &= beside > r + tau
        out[passed] = THROUGH
    return out


def ask_four(image, q, **how):
    """The answer of ask, which may say "through" only if the beams of both rings in the
    next column, on the other side of the point, ended beyond it too."""
    out = ask(image, q, **how)
    t = np.flatnonzero(out == THROUGH)
    az, el, r = to_sensor(q[t], image["o"], image["R"])
    k, _, other = beams_around(image, az, el)
    c, limit = cell_of(az), r + margin(r)
    farther, stopped = np.ones(len(t), bool), np.zeros(len(t), bool)
    for ring in (k, other):
        turn = (az - image["az"][ring, c] + np.pi) % (2 * np.pi) - np.pi
        seen = image["near"][ring, (c + np.where(turn >= 0, 1, -1)) % CELLS]
        with np.errstate(invalid="ignore"):
            farther &= seen > limit
            stopped |= seen <= limit
    out[t[~farther]] = NONE
    out[t[stopped]] = CONFIRMED  # a surface among the four
    return out


def count(images, q, asking=ask, **how):
    """How many sweeps say "through" and how many say "confirmed", for every point."""
    through, confirmed = np.zeros(len(q), int), np.zeros(len(q), int)
    for image in images:
        a = asking(image, q, **how)
        through += a == THROUGH
        confirmed += a == CONFIRMED
    return through, confirmed


def gone(through, confirmed, least=2):
    """The rule of the lab: seen through at least twice, and at least as often as
    confirmed."""
    return (through >= least) & (through >= confirmed)


# ---------------------------------------------------------------- a known change (38.1)
def add_walker(p, o, centre, radius=0.3, head=0.2, feet=2.0):
    """Cut the rays from o to p (n, 3) short where they enter an upright cylinder that
    reaches from `head` to `feet` metres below the sensor; new end points and a mask."""
    d, f = p - o, o[:, :2] - centre
    a, b = (d[:, :2] ** 2).sum(1), (d[:, :2] * f).sum(1)
    root = b * b - a * ((f**2).sum(1) - radius**2)
    s = (-b - np.sqrt(np.maximum(root, 0))) / np.maximum(a, 1e-12)
    z = s * d[:, 2]
    hit = (root >= 0) & (s > 0) & (s < 1) & (z <= -head) & (z >= -feet)
    return np.where(hit[:, None], o + s[:, None] * d, p), hit


# -------------------------------------------------------- shares with error bars (38.2)
def by_block(xy, flag, size=5.0):
    """Number of points and of flags in every square block of the plan, as {block: (n,
    k)}."""
    block, i = np.unique(np.floor(xy / size).astype(int), axis=0, return_inverse=True)
    n, k = np.bincount(i.ravel()), np.bincount(i.ravel(), flag)
    return {tuple(b): (n_, k_) for b, n_, k_ in zip(block.tolist(), n, k)}


def difference(a, b, rounds=2000, seed=0):
    """Difference of the flagged shares of two comparisons, over the blocks they have in
    common, with its standard error from resampling blocks."""
    both = sorted(set(a) & set(b))
    A, B = (np.array([x[k] for k in both], float) for x in (a, b))
    pick = np.random.default_rng(seed).integers(0, len(both), (rounds, len(both)))
    share = lambda X: X[pick, 1].sum(1) / X[pick, 0].sum(1)
    d = share(A) - share(B)
    return (
        A[:, 1].sum() / A[:, 0].sum() - B[:, 1].sum() / B[:, 0].sum(),
        d.std(),
        len(both),
    )
