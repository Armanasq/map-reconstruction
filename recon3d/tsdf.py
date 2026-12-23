"""Signed distances, their average, and the surface in it. Begun in Chapter 18 with one row of voxels. Metres."""
import numpy as np
from skimage.measure import marching_cubes

from .voxels import pack, ray_keys, unpack


def ramp(depth, reading, trunc):
    """The signed distance a reading gives to voxels at `depth` along the beam: positive in front, NaN where it says nothing."""
    d = reading - depth
    return np.where(d < -trunc, np.nan, np.minimum(d, trunc))


def add(D, W, d, w=1.0):
    """Take one more ramp d of weight w into the running mean D with total weight W."""
    seen = ~np.isnan(d)
    D[seen] = (W[seen] * D[seen] + w * d[seen]) / (W[seen] + w)
    W[seen] += w


def crossing(depth, D, W):
    """Where D falls through zero between two neighbouring voxels that have both been seen; one depth per surface."""
    a, b = D[:-1], D[1:]
    i = np.flatnonzero((W[:-1] > 0) & (W[1:] > 0) & (a > 0) & (b <= 0))
    return depth[i] + (depth[i + 1] - depth[i]) * D[i] / (D[i] - D[i + 1])


# three dimensions, from the chapter's build page

def updates(o, p, size=0.05, trunc=0.15, kind="proj"):
    """The voxels rays o -> p (n, 3) reach within the band: indices (m, 3), signed distances (m,), the ray of each (m,)."""
    rho = np.linalg.norm(p - o, axis=1); u = (p - o) / rho[:, None]
    a, b = p - trunc * u, p + trunc * u
    k, r = ray_keys(a, b, size)
    k = np.r_[k, np.floor(b / size).astype(np.int64)]; r = np.r_[r, np.arange(len(p))]
    c = (k + 0.5) * size
    if kind == "proj":
        d = rho[r] - np.einsum("ij,ij->i", c - o[r], u[r])
    else:
        d = np.linalg.norm(p[r] - c, axis=1) * np.sign(np.einsum("ij,ij->i", c - o[r], p[r] - c))
    keep = d > -trunc
    return k[keep], np.minimum(d[keep], trunc), r[keep]


def fuse(o, p, size=0.05, trunc=0.15, kind="proj", weight=None, shelf=None):
    """Mean signed distance and count per voxel, as sorted packed keys, D and W.

    weight: one number per ray (n,), what each of its updates counts; None counts them all alike. shelf: the depth in metres behind
    the surface up to which an update counts in full before it fades (see fade); None lets it count in full to the end of the
    band. With either of them W is the sum of the weights, a float."""
    k, d, r = updates(o, p, size, trunc, kind)
    if weight is None and shelf is None:
        u, inv = np.unique(pack(k), return_inverse=True)
        W = np.bincount(inv, minlength=len(u))
        return u, np.bincount(inv, d, len(u)) / W, W
    w = np.ones(len(d)) if weight is None else np.asarray(weight, float)[r]
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("weights must be finite and not negative")
    if shelf is not None:
        w = w * fade(d, trunc, shelf)
    k, d, w = k[w > 0], d[w > 0], w[w > 0]              # a voxel nobody vouches for stays unseen
    u, inv = np.unique(pack(k), return_inverse=True)
    W = np.bincount(inv, w, len(u))
    return u, np.bincount(inv, w * d, len(u)) / W, W


def fade(d, trunc=0.15, shelf=0.05):
    """What an update of signed distance d counts: 1 in front of the surface and down to `shelf` behind it, then on a straight line
    to 0 at the end of the band (Section 18.3)."""
    if not 0 <= shelf < trunc:
        raise ValueError("the shelf has to end inside the band")
    return np.clip((np.asarray(d) + trunc) / (trunc - shelf), 0, 1)


def facing(o, p, normal):
    """Cosine (n,) of the angle between each ray o -> p and the surface normal (n, 3) where it ends: 1 head on, 0 along the
    surface. The sign of the normal does not matter (Section 18.4)."""
    u = p - o
    return np.abs(np.einsum("ij,ij->i", u, normal)) / np.linalg.norm(u, axis=1)


def mesh(key, D, W, lo_k, hi_k, size=0.05, trunc=0.15, allow_degenerate=True, least=0):
    """Vertices (m, 3) in metres and triangles (f, 3) of the zero level in the columns lo_k to hi_k; only between voxels that were seen.

    A voxel whose distance is exactly 0 puts one vertex per edge on its own centre, and triangles between them have no area.
    They do not change the surface, only code that divides by an area; allow_degenerate=False leaves them out (scikit-image).
    least: a triangle is kept only between voxels with at least this weight. The surface that stays does not move."""
    k = unpack(key)
    sel = np.all((k[:, :2] >= lo_k) & (k[:, :2] <= hi_k), 1)
    k, D, W = k[sel], D[sel], W[sel]
    lo = np.r_[lo_k, k[:, 2].min()]
    shape = np.r_[hi_k - lo_k + 1, k[:, 2].max() - lo[2] + 1]
    Dd = np.full(shape, trunc); Wd = np.zeros(shape)
    ix = tuple((k - lo).T); Dd[ix] = D; Wd[ix] = W
    vs, fs, _, _ = marching_cubes(Dd, level=0.0, allow_degenerate=allow_degenerate)
    vs = vs.astype(np.float64) * size            # scaled here: with a spacing, allow_degenerate=False returns float32, too coarse for the test below
    seen = (Wd > 0) & (Wd >= least); g = vs / size; top = shape - 1
    a = np.clip(np.floor(g + 1e-6).astype(int), 0, top)
    b = np.clip(np.ceil(g - 1e-6).astype(int), 0, top)
    good = seen[tuple(a.T)] & seen[tuple(b.T)]
    fs = fs[good[fs].all(1)]
    used = np.unique(fs); remap = np.full(len(vs), -1); remap[used] = np.arange(len(used))
    return vs[used] + lo * size + size / 2, remap[fs]
