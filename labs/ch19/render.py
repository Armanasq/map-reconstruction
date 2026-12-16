"""Chapter 19: an orthographic point renderer for meshes coloured by their error, used by errmesh.py and grow.py.

Each vertex is drawn as one pixel, the nearest to the camera wins, and its colour is shaded by its normal. The mesh
vertices are 5 or 10 cm apart, so at the pixel sizes used here every pixel of a surface holds at least one of them.
"""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from labs.ch01.chart import NO_SURVEY, SEQ_BLUE

CAP, NODATA = 0.25, to_rgb(NO_SURVEY)
CMAP = LinearSegmentedColormap.from_list("course_blue", SEQ_BLUE)      # the course's sequential blue, light = small error


def frame(az, el):
    """Rotation to camera coordinates (u right, w up, d depth away from the camera) for a camera looking towards
    azimuth az (degrees from +x, anticlockwise) and el degrees below the horizon."""
    a, e = np.radians(az), np.radians(el)
    f = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), -np.sin(e)])      # viewing direction
    r = np.array([np.sin(a), -np.cos(a), 0.0]); up = np.cross(r, f)
    return np.stack([r, up, f])


def project(X, R):
    return X @ R.T


def colours(err, N, R):
    """The course's sequential blue of the error capped at CAP, grey where err is NaN, shaded by the normal against the viewing direction."""
    c = CMAP(np.clip(err / CAP, 0, 1))[:, :3]; c[np.isnan(err)] = NODATA
    shade = 0.35 + 0.65 * np.abs(N @ R[2]); return c * shade[:, None]


def raster(X, C, R, box, px, bg):
    """X world points, C RGB in 0-1, box (u0, u1, w0, w1) in camera units, px metres per pixel. Returns uint8 HxWx3."""
    Y = project(X, R); u0, u1, w0, w1 = box; W, H = int(np.ceil((u1 - u0) / px)), int(np.ceil((w1 - w0) / px))
    i = np.floor((Y[:, 0] - u0) / px).astype(np.int64); j = np.floor((w1 - Y[:, 1]) / px).astype(np.int64)
    ok = (i >= 0) & (i < W) & (j >= 0) & (j < H); i, j, d, C = i[ok], j[ok], Y[ok, 2], C[ok]
    pix = j * W + i; o = np.lexsort((d, pix)); first = np.r_[True, pix[o][1:] != pix[o][:-1]]; k = o[first]
    img = np.empty((H * W, 3)); img[:] = np.asarray(bg, float) / 255; img[pix[k]] = C[k]
    img = img.reshape(H, W, 3); hit = np.zeros(H * W, bool); hit[pix[k]] = True; hit = hit.reshape(H, W)
    for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0)):                         # one pass of hole filling: an empty
        src = np.roll(np.roll(hit, di, 0), dj, 1); fill = ~hit & src           # pixel takes a drawn neighbour's colour
        img[fill] = np.roll(np.roll(img, di, 0), dj, 1)[fill]; hit = hit | fill
    return (img * 255 + 0.5).astype(np.uint8)


def bounds(X, R, pad=1.0):
    Y = project(X, R); return (Y[:, 0].min() - pad, Y[:, 0].max() + pad, Y[:, 1].min() - pad, Y[:, 1].max() + pad)
