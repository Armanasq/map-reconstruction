"""Images from densities on a grid (Chapter 35) and from Gaussians (Chapter 36), with
the derivatives that fit both to photographs. numpy and scipy only.

Arrays along rays are (rays, bins). sigma is a density per metre, delta the length of a
bin in metres, T[:, k] the share of the light that passes everything in front of bin k.
Images are float, 0 to 1. K has the centre of the first pixel at (0, 0); a pose T is 4 x
4 "camera from world", x right, y down, z forward."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix


# ---------------------------------------------------------------- one ray (35.1)
def weights(sigma, delta):
    """Share of the ray that stops in each bin (rays, bins), and the share that is left
    in front of each bin and behind the last one (rays, bins + 1)."""
    crossed = np.cumsum(sigma * delta, axis=-1)
    T = np.exp(-np.concatenate([np.zeros_like(crossed[..., :1]), crossed], axis=-1))
    return T[..., :-1] - T[..., 1:], T


def composite(sigma, colour, delta, behind=0.0):
    """Colour (rays, channels) of rays through bins of constant sigma (rays, bins) and
    colour (rays, bins, channels), in front of a background."""
    w, T = weights(sigma, delta)
    return (w[..., None] * colour).sum(-2) + T[..., -1:] * behind, w, T


def composite_back(g, colour, delta, w, T, behind=0.0):
    """From dL/d(pixel) g (rays, channels) to dL/dsigma (rays, bins) and dL/dcolour."""
    part = w[..., None] * colour
    farther = np.cumsum(part[..., ::-1, :], axis=-2)[..., ::-1, :] - part
    farther = farther + T[..., -1:, None] * behind
    slope = T[..., 1:, None] * colour - farther
    return (slope * g[..., None, :]).sum(-1) * delta, w[..., None] * g[..., None, :]


def by_differences(f, x, h=1e-6):
    """Derivative of f by every number in x, by moving each a little both ways."""
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        g[i] = (f(up) - f(down)) / (2 * h)
    return g


def resample(edges, w, n, rng):
    """n further positions on each ray (rays, n), drawn where the weights w lie."""
    p = w + 1e-5
    share = np.cumsum(p / p.sum(1, keepdims=True), axis=1)
    share[:, -1] = 1
    share = np.concatenate([np.zeros((len(w), 1)), share], axis=1)
    row = np.arange(len(w))[:, None]
    u = rng.random((len(w), n))
    i = np.searchsorted((share + 2 * row).ravel(), (u + 2 * row).ravel(), side="right")
    i = i.reshape(u.shape) - 1 - row * share.shape[1]
    low, high = share[row, i], share[row, i + 1]
    return edges[row, i] + (u - low) / (high - low) * (
        edges[row, i + 1] - edges[row, i]
    )


# ------------------------------------------------------------- a field on a grid (35.2)
def reading(x, shape):
    """Sparse matrix (points, corners). Row n holds the 2^D weights with which the point
    x[n], counted in cells, reads the corners of its cell by linear interpolation."""
    n, D = x.shape
    low = np.clip(np.floor(x), 0, np.array(shape) - 2).astype(np.int32)
    along = (x - low).astype(np.float32)
    corner = np.zeros((n, 1), np.int32)
    weight = np.ones((n, 1), np.float32)
    for k in range(D):
        f = along[:, k : k + 1]
        corner = corner * shape[k] + low[:, k : k + 1]
        corner = np.concatenate([corner, corner + 1], axis=1)
        weight = np.concatenate([weight * (1 - f), weight * f], axis=1)
    row_ends = np.arange(n + 1) * 2**D
    return csr_matrix(
        (weight.ravel(), corner.ravel(), row_ends), (n, int(np.prod(shape)))
    )


def squash(x):
    """Any number to one between 0 and 1."""
    return 0.5 * (1 + np.tanh(x / 2))


class Field:
    """Density and colour on the corners of a grid over the box lo to hi, linear between
    them. The stored numbers are free; softplus makes a density of the first, squash
    colours of the others."""

    def __init__(self, lo, hi, cell, channels=3, sigma=0.1):
        self.lo, self.cell = np.asarray(lo, float), cell
        steps = np.round((np.asarray(hi) - self.lo) / cell).astype(int)
        self.shape = tuple(int(s) + 1 for s in steps)
        self.hi = self.lo + steps * cell
        self.raw = np.zeros((int(np.prod(self.shape)), 1 + channels), np.float32)
        self.raw[:, 0] = np.log(np.expm1(sigma))

    def look(self, x):
        """Density (n,) and colour (n, channels) at points x (n, D), and what `back`
        needs."""
        A = reading((x - self.lo) / self.cell, self.shape)
        raw = A @ self.raw
        return np.logaddexp(0, raw[:, 0]), squash(raw[:, 1:]), (A, raw)

    def back(self, g_sigma, g_colour, memo):
        """dL/d(stored numbers) from dL/dsigma (n,) and dL/dcolour (n, channels)."""
        A, raw = memo
        c = squash(raw[:, 1:])
        g = np.column_stack([g_sigma * squash(raw[:, 0]), g_colour * c * (1 - c)])
        return A.T @ g.astype(np.float32)


class Adam:
    """Gradient descent with a step size of its own for every number."""

    def __init__(self, p, rate):
        self.p, self.rate, self.n = p, rate, 0
        self.mean, self.square = np.zeros_like(p), np.zeros_like(p)

    def step(self, g):
        self.n += 1
        self.mean += 0.1 * (g - self.mean)
        self.square += 0.001 * (g * g - self.square)
        size = np.sqrt(self.square / (1 - 0.999**self.n)) + 1e-8
        self.p -= self.rate * self.mean / (1 - 0.9**self.n) / size


def span(o, d, lo, hi):
    """Where rays o + t d enter and leave the box lo to hi; leave <= enter for a
    miss."""
    d = np.where(d == 0, 1e-300, d)
    a, b = (lo - o) / d, (hi - o) / d
    return np.minimum(a, b).max(1).clip(0), np.maximum(a, b).min(1)


def bins(near, far, n, rng=None):
    """Edges (rays, n + 1) of n equal bins from near to far; with rng, the inner edges
    are moved by up to half a bin."""
    u = np.tile(np.linspace(0, 1, n + 1), (len(near), 1))
    if rng is not None:
        u[:, 1:-1] += (rng.random((len(near), n - 1)) - 0.5) / n
    return near[:, None] + (far - near)[:, None] * u


def march(field, o, d, edges, behind=0.0):
    """Colour of the rays (o, d), their weights, light and bin middles; and a memo."""
    middle, delta = (edges[:, 1:] + edges[:, :-1]) / 2, np.diff(edges)
    x = o[:, None] + middle[..., None] * d[:, None]
    sigma, colour, memo = field.look(x.reshape(-1, o.shape[1]))
    sigma, colour = sigma.reshape(middle.shape), colour.reshape(*middle.shape, -1)
    C, w, T = composite(sigma, colour, delta, behind)
    return C, w, T, middle, (colour, delta, memo)


def march_back(field, g, w, T, memo, behind=0.0):
    """dL/d(stored numbers) of the field from dL/d(pixel) g."""
    colour, delta, inner = memo
    gs, gc = composite_back(g, colour, delta, w, T, behind)
    return field.back(gs.ravel(), gc.reshape(-1, gc.shape[-1]), inner)


# ---------------------------------------------------------------- depth (35.3, 35.4)
def mean_depth(w, middle):
    """Mean of the places where the ray stops, NaN where less than half of it does."""
    stopped = w.sum(1)
    ok = stopped > 0.5
    return np.where(ok, (w * middle).sum(1) / np.where(ok, stopped, 1), np.nan)


def half_depth(T, edges):
    """Where half of the ray has stopped, NaN if that never happens."""
    k = np.argmax(T < 0.5, axis=1)  # 0 when there is none, because T starts at 1
    r = np.arange(len(T))
    a, b = np.log(T[r, k - 1]), np.log(np.maximum(T[r, k], 1e-300))
    f = np.where(k > 0, (np.log(0.5) - a) / np.where(k > 0, b - a, 1), np.nan)
    return edges[r, k - 1] + f * (edges[r, k] - edges[r, k - 1])


def return_loss(sigma, delta, middle, r, half):
    """Minus the log of the chance that a ray stops within `half` of the measured range
    r, averaged over the rays, and its derivative with respect to sigma."""
    inside = np.abs(middle - r[:, None]) <= half
    before = (middle < r[:, None]) & ~inside
    tau = sigma * delta
    t_in = np.maximum((tau * inside).sum(1), 1e-6)
    loss = (tau * before).sum(1) - np.log(-np.expm1(-t_in))
    g = before - inside / np.expm1(t_in)[:, None]
    return loss.mean(), g * delta / len(r)


# ---------------------------------------------------------------- photographs
def pixel_rays(K, T, shape):
    """Origin and unit direction (h w, 3) in the world of the ray of every pixel."""
    v, u = np.mgrid[: shape[0], : shape[1]]
    d = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3) @ np.linalg.inv(K).T
    d = d / np.linalg.norm(d, axis=1, keepdims=True) @ T[:3, :3]
    return np.tile(-T[:3, :3].T @ T[:3, 3], (len(d), 1)), d


def psnr(a, b):
    """Peak signal-to-noise ratio in dB of images between 0 and 1."""
    return float(-10 * np.log10(np.mean((np.asarray(a, float) - b) ** 2)))


def ssim(a, b, s=1.5):
    """Structural similarity of two images (h, w, channels): means, spreads and
    correlation in windows of 11 x 11 with Gaussian weights."""
    mean = lambda x: gaussian_filter(x, (s, s, 0), truncate=3.5)
    ma, mb, n = mean(a), mean(b), 121 / 120
    va, vb = n * (mean(a * a) - ma**2), n * (mean(b * b) - mb**2)
    vab = n * (mean(a * b) - ma * mb)
    c1, c2 = 0.01**2, 0.03**2
    s = (2 * ma * mb + c1) * (2 * vab + c2) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    return float(s[5:-5, 5:-5].mean())


# ---------------------------------------------------------------- Gaussians (36.1)
DILATION, CUT = 0.3, 1 / 255  # px^2 added to every projection; smallest alpha drawn


def project(mean, shape, T, K):
    """Gaussians with means (n, 3) and covariances shape shape^T, shape (n, 3, 3), in a
    pinhole image: centres (n, 2), covariances (n, 2, 2) in px^2, depths, and a memo."""
    f = np.array([K[0, 0], K[1, 1]])
    p = mean @ T[:3, :3].T + T[:3, 3]
    B = T[:3, :3] @ shape  # (n, 3, 3), in the axes of the camera
    z = p[:, 2]
    q = p[:, :2] / z[:, None]
    M = (f / z[:, None])[:, :, None] * (B[:, :2] - q[:, :, None] * B[:, 2:])  # J B
    S = M @ M.transpose(0, 2, 1) + DILATION * np.eye(2)
    return f * q + K[:2, 2], S, z, (f, q, B, M, T[:3, :3])


def project_back(g_uv, g_S, z, memo):
    """From dL/d(centre) (n, 2) and dL/d(covariance) (n, 2, 2) to dL/dmean,
    dL/dshape."""
    f, q, B, M, R = memo
    g_M = 2 * g_S @ M  # (n, 2, 3)
    fz = f / z[:, None]
    g_xy = fz * g_uv - fz / z[:, None] * np.einsum("nij,nj->ni", g_M, B[:, 2])
    g_z = -(fz * q * g_uv).sum(1) - (g_M * M).sum((1, 2)) / z
    g_z += (fz / z[:, None] * q * np.einsum("nij,nj->ni", g_M, B[:, 2])).sum(1)
    g_B = np.concatenate([fz[:, :, None] * g_M, np.zeros((len(z), 1, 3))], axis=1)
    g_B[:, 2] = -np.einsum("ni,nij->nj", fz * q, g_M)
    return np.column_stack([g_xy, g_z]) @ R, R.T @ g_B


def footprints(uv, S, opacity, size):
    """Every pair (Gaussian, pixel) whose alpha may reach the cut: index of the
    Gaussian, column and row of the pixel."""
    h, w = size
    reach = np.sqrt(2 * np.log(np.maximum(opacity / CUT, 1)))[:, None]
    reach = reach * np.sqrt(np.stack([S[:, 0, 0], S[:, 1, 1]], -1))
    first = np.ceil(np.clip(uv - reach, 0, [w, h])).astype(np.int64)
    last = np.floor(np.clip(uv + reach, -1, [w - 1, h - 1])).astype(np.int64)
    wide, high = np.maximum(last - first + 1, 0).T
    who = np.repeat(np.arange(len(uv)), wide * high)
    place = np.arange(len(who)) - np.repeat(
        np.cumsum(wide * high) - wide * high, wide * high
    )
    return who, first[who, 0] + place % wide[who], first[who, 1] + place // wide[who]


def splat(mean, shape, opacity, colour, T, K, size, behind=0.0, near=0.2):
    """Image (h w, channels) of Gaussians with the given opacities (n,) and colours
    (n, channels) on a background, the light left in each pixel, and a memo."""
    front = np.flatnonzero(mean @ T[2, :3] + T[2, 3] > near)
    uv, S, z, inner = project(mean[front], shape[front], T, K)
    order = np.argsort(z)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    who, u, v = footprints(uv, S, opacity[front], size)
    P = np.linalg.inv(S)
    e = np.stack([u, v], -1) - uv[who]
    Pe = np.einsum("nij,nj->ni", P[who], e)
    alpha = opacity[front][who] * np.exp(-0.5 * (e * Pe).sum(1))
    pixel = v * size[1] + u
    drawn = np.flatnonzero(alpha >= CUT)
    drawn = drawn[np.lexsort((rank[who[drawn]], pixel[drawn]))]  # by pixel, then depth
    who, pixel, alpha, Pe = who[drawn], pixel[drawn], alpha[drawn], Pe[drawn]
    alpha = np.minimum(alpha, 1 - 1e-6)
    n = size[0] * size[1]
    blocked = np.log1p(-alpha)
    before = np.cumsum(blocked) - blocked  # of all fragments so far
    start = np.searchsorted(pixel, pixel)
    light = np.exp(before - before[start]) if len(pixel) else before
    c = colour[front]
    w = light * alpha
    left = np.exp(np.bincount(pixel, blocked, n))
    C = np.stack([np.bincount(pixel, w * c[who, k], n) for k in range(c.shape[1])], -1)
    C = C + left[:, None] * behind
    memo = front, inner, z, who, pixel, alpha, Pe, light, w, start
    return C, left, memo


def splat_back(g, opacity, colour, left, memo, behind=0.0):
    """From dL/d(pixel) g (h w, channels) to the derivatives in mean, shape, opacity and
    colour of every Gaussian."""
    front, inner, z, who, pixel, alpha, Pe, light, w, start = memo
    c, m = colour[front][who], len(front)
    total = lambda x: np.bincount(who, x, m)
    g_alpha = np.zeros(len(who))
    g_colour = np.zeros((m, c.shape[1]))
    for k in range(c.shape[1]):
        part = w * c[:, k]
        upto = np.cumsum(part)
        whole = np.bincount(pixel, part, len(g))[pixel]
        farther = whole - (upto - (upto - part)[start]) + left[pixel] * behind
        g_alpha += g[pixel, k] * (light * c[:, k] - farther / (1 - alpha))
        g_colour[:, k] = total(g[pixel, k] * w)
    ga = g_alpha * alpha
    g_uv = np.stack([total(ga * Pe[:, i]) for i in (0, 1)], -1)
    g_S = np.stack(
        [total(0.5 * ga * Pe[:, i] * Pe[:, j]) for i in (0, 1) for j in (0, 1)], -1
    )
    g_mean, g_shape = project_back(g_uv, g_S.reshape(-1, 2, 2), z, inner)
    out = [np.zeros((len(opacity), *x.shape[1:])) for x in (g_mean, g_shape, g_colour)]
    for full, x in zip(out, (g_mean, g_shape, g_colour)):
        full[front] = x
    g_opacity = np.zeros(len(opacity))
    g_opacity[front] = total(ga) / opacity[front]
    return out[0], out[1], g_opacity, out[2]


# ---------------------------------------------------------------- the facade (35.1)
HELD, TRAIN = 820, (816, 817, 818, 819, 821, 822, 823, 824)
LO, HI = np.array([-6.0, -4.0, 1.2]), np.array([6.0, 2.4, 6.2])  # box in metres


class Facade:
    """Nine photographs of one stretch of wall, taken while walking past it, and the
    LiDAR sweeps of the same moments. Everything is in the axes of the camera of
    photograph 820, in metres: x right, y down, z towards the wall."""

    def __init__(self, benchmark="runs/nvs/nvs_keble_04", factor=5):
        from recon3d import spires as SP
        from recon3d.stereo import benchmark_views, metric_poses

        self.views = benchmark_views(benchmark)
        self.ts, self.T = SP.tum(SP.seq_dir("kb04") / "processed/trajectory/gt-tum.txt")
        poses, _, _ = metric_poses(self.views, self.ts, self.T)
        self.frame, self.poses = poses[HELD], poses @ np.linalg.inv(poses[HELD])
        self.sweeps, self.factor = SP.Sweeps("kb04"), factor

    def photo(self, i):
        """Colour image (h, w, 3) and calibration of photograph i, reduced by factor."""
        from PIL import Image

        from recon3d.stereo import shrink

        full = np.asarray(Image.open(self.views[i]["path"]).convert("RGB"), float) / 255
        planes = [
            shrink(full[..., k], self.views[i]["K"], self.factor) for k in range(3)
        ]
        return np.stack([p[0] for p in planes], -1), planes[0][1]

    def rays(self, i):
        """Of photograph i: origins, directions and colours of the pixels whose rays
        leave the box through its back or its floor, and the mask (h, w) of these
        pixels."""
        image, K = self.photo(i)
        o, d = pixel_rays(K, self.poses[i], image.shape[:2])
        enter, leave = span(o, d, LO, HI)
        end = o + leave[:, None] * d
        keep = (leave > enter) & (
            (end[:, 2] > HI[2] - 1e-6) | (end[:, 1] > HI[1] - 1e-6)
        )
        return (
            o[keep],
            d[keep],
            image.reshape(-1, 3)[keep],
            keep.reshape(image.shape[:2]),
        )

    def returns(self, i):
        """The sweep taken with photograph i: origins and end points of the rays that
        end inside the box."""
        from recon3d import spires as SP

        s = np.argmin(np.abs(self.sweeps.t + 0.05 - self.views[i]["t"]))
        a = self.sweeps[s]
        x = SP.deskew(a[~SP.dual_duplicate_mask(a)], self.ts, self.T)
        R, t = self.frame[:3, :3], self.frame[:3, 3]
        o, p = x["o"] @ R.T + t, x["p"] @ R.T + t
        inside = ((p > LO) & (p < HI)).all(1)
        return o[inside], p[inside]
